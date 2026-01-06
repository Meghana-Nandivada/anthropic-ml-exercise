# Code Review

What was going wrong, and how I kind of fixed it

# Transformer input shape mismatch
The provided embedding layer was producing tensors in “batch, sequence length, embedding size” format.
However, nn.TransformerEncoder in PyTorch expects (sequence length, batch, embedding size) by default.
Because of this, the model could either:
crash with a shape error, or worse, run without errors but learn the wrong thing.

What can be done:
Can create the Transformer encoder with ‘batch_first=True’ so everything consistently stays in (batch, seq, d_model) format. This avoids unnecessary transposes and prevents silent bugs

# No positional information
Transformers don’t naturally understand word order. Without positional information, for example, “movie was good” and “good was movie” as the same sentence. The model treats it as the same.
What can be done:
I added positional embeddings (learned positional embeddings) so the model might know where each token appears in the sequence.

# It was missing a causal mask
If the model is being used for next-token prediction, it should not be allowed to see future tokens. Because without a causal mask, the model can/will “cheat” by looking ahead, which causes data leakage.
What can be done:
I added a causal attention mask so each token can only attend to itself and past tokens, which might not be needed for SST-2 datasets, but I did it anyways. So that the model can be used on other datasets.

# Training loop bug: gradients kept accumulating
Need to reset gradients between batches. As a result, gradients kept piling up across iterations, which can cause unstable training and exploding gradients.
What can be done:
 I added optimizer.zero_grad(set_to_none=True) at the start of every training step, before calling backward().

# Missing model.train() and device handling
Without explicitly setting model.train(), layers like dropout and layer normalization may behave incorrectly.
Also, the model and data were not consistently moved to the GPU.
What can be done:
We can call  model.train() during training or move both model and tensors to the correct device using .to(device)


# Padding was not handled
Since input sequences are padded to the same length, the Transformer was attending to padding tokens, which adds noise.
Also, the loss function was incorrectly penalizing predictions on padding positions.
What can be done:
Passed src_key_padding_mask to the Transformer so it ignores padding tokens
Used ignore_index=pad_id in CrossEntropyLoss so padding doesn’t affect the loss


# Unsafe use of .view()
After transpose operations, tensors may become non-contiguous. Using .view() on such tensors can cause runtime errors or incorrect reshaping.
What can be done:
Replace .view() with .reshape(), which safely handles non-contiguous tensors.


# Performance and efficiency improvements

# Mixed Precision Training (AMP)
To speed up training and reduce GPU memory usage, we can use automatic mixed precision.
Implementation below:
torch.cuda.amp.autocast and GradScaler

# Gradient clipping
Transformers can sometimes produce very large gradients, especially early in training.
What can be done:
Used gradient clipping to keep gradients stable, like below:
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)

# Reduced excessive logging
Printing loss for every batch slows training and clutters logs.
What can be done:
We can print metrics every few steps and track running averages instead.

# Consistent batch_first=True
Keeping tensors batch-first avoids repeated transposes and reduces the chance of non-contiguous tensors.


# Best practices 
Add docstrings with expected shapes:
	inputs: (batch, seq)
	outputs: (batch, seq, vocab)
Add type hints for readability.
Add validation loop (model.eval() + torch.no_grad()).
Add seed setting for reproducibility.
Add basic checks (e.g., x.dtype == torch.long for embedding).
Make optimizer/lr configurable + add scheduler.



# Rationale for the changes 
Fixed shape correctness (batch_first=True) so the transformer sees the right tensor layout.
Added positional embeddings so order matters.
Added causal masking for proper language modeling (prevents “cheating” by attending to future tokens).
Fixed training loop (zeroing gradients, AMP, clipping, logging cadence).
Added padding mask + ignore_index to avoid training on pad tokens.


# FIXED LINES
# 1. Transformer input shape fix
# BEFORE:
nn.TransformerEncoderLayer(d_model, nhead)

# AFTER:
nn.TransformerEncoderLayer(
    d_model=d_model,
    nhead=nhead,
    batch_first=True
)


# 2. Positional embeddings added
# BEFORE:
x = self.embedding(x)

# AFTER:
pos = torch.arange(seq_len, device=x.device).unsqueeze(0).expand(batch_size, seq_len)
x = self.token_emb(x) * math.sqrt(self.d_model) + self.pos_emb(pos)


# 3. Causal attention mask added
attn_mask = torch.triu(
    torch.full((seq_len, seq_len), float("-inf"), device=x.device),
    diagonal=1
)


# 4. Padding mask passed to Transformer
outputs = self.transformer(
    x,
    mask=attn_mask,
    src_key_padding_mask=key_padding_mask
)


# 5. Gradient accumulation bug fixed
# BEFORE:
loss.backward()
optimizer.step()

# AFTER:
optimizer.zero_grad(set_to_none=True)
loss.backward()
optimizer.step()


# 6. model.train() and device handling
model.to(device)
model.train()
inputs = inputs.to(device)
targets = targets.to(device)


# 7. Padding ignored in loss
loss_fn = nn.CrossEntropyLoss(ignore_index=pad_id)


# 8. Unsafe view() replaced
# BEFORE:
outputs.view(-1, outputs.size(-1))

# AFTER:
outputs.reshape(-1, outputs.size(-1))


# 9. Mixed Precision Training added
with torch.cuda.amp.autocast(enabled=use_amp):
    loss = loss_fn(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))

scaler.scale(loss).backward()
scaler.step(optimizer)
scaler.update()


# 10. Gradient clipping
torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)


# 11. Reduced logging frequency
if step % log_every == 0:
    print(f"loss: {avg_loss}")


# 12. Validation best practice
model.eval()
with torch.no_grad():
    val_loss = evaluate(model, val_data)
model.train()
