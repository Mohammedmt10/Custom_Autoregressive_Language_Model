# Custom Autoregressive Language Model

MiniLLM is a 2.76-million-parameter, character-level language model built from scratch in PyTorch. It learns to predict the next character in Tiny Shakespeare, then uses those predictions to extend a prompt one character at a time. The [notebook](Custom_Autoregressive_Language_Model.ipynb) contains the full workflow, from building the vocabulary to plotting validation loss and sampling text.

[Open in Google Colab](https://colab.research.google.com/github/Mohammedmt10/Custom_Autoregressive_Language_Model/blob/main/Custom_Autoregressive_Language_Model.ipynb)

## Run the notebook

**Colab.** Open the notebook, select a GPU runtime, and run the code cells from the imports through the temperature comparison. Stop after that comparison. The remaining cells contain a separate GitHub publishing example.

**Local Jupyter.** From the repository directory, install the dependencies into your Python environment and open the notebook.

```bash
python -m pip install jupyter torch matplotlib
jupyter notebook Custom_Autoregressive_Language_Model.ipynb
```

The notebook uses CUDA when PyTorch detects it and otherwise runs on CPU. The default training run is intended for a GPU. For a quick CPU run, lower `BATCH_SIZE`, `MAX_STEPS`, and `EVAL_STEPS` in the training hyperparameter cell.

The first run downloads [Tiny Shakespeare](https://github.com/karpathy/char-rnn/blob/master/data/tinyshakespeare/input.txt) as `shakespeare.txt` in the notebook's working directory. Later runs reuse that file.

## How it works

1. **Prepare next-character examples.** The notebook maps the corpus's 65 unique characters to integer IDs. It uses the first 90% of the text for training and the final 10% for validation. Each example pairs a random span of text with the same span shifted one character forward.
2. **Predict at each position.** A decoder-only Transformer embeds the input characters and uses causal grouped-query attention (GQA) to keep each position's attention on the current and preceding characters. Eight query heads share two key/value heads. Rotary positional embeddings (RoPE) rotate the queries and keys to encode position.
3. **Transform and score.** Each block uses a SwiGLU feed-forward network, residual connections, and normalization before its attention and feed-forward layers. The output projection shares its weights with the input embeddings and produces a score for each vocabulary character.
4. **Train and compare losses.** The model minimizes next-character cross-entropy with AdamW and gradient clipping. The notebook periodically estimates training and validation loss on sampled batches and plots both against the loss of a uniform guess.

The notebook's custom `RMSNorm` layer computes the root mean square across sequence positions. Standard Transformer RMSNorm computes it across features independently at each position. Consequently, the attention mask is causal, while the normalization can mix information across positions during training.

## Default configuration

| Setting | Value |
| --- | ---: |
| Trainable parameters | 2,763,264 |
| Transformer blocks | 4 |
| Embedding width | 256 |
| Query heads / key-value heads | 8 / 2 |
| SwiGLU hidden width | 680 |
| Context window | 256 characters |
| Dropout | 0.2 |
| Batch size | 64 sequences |
| Optimizer learning rate | 0.0003 |
| Training steps | 3,000 |
| Evaluation interval | 250 steps, plus the final step |

## Generate text

After training and running the cell that defines `generate`, try a prompt in a new notebook cell.

```python
print(generate(model, "ROMEO:\n", max_new_tokens=300, temperature=0.8))
```

Use a nonempty prompt made up of characters in the training corpus. The function returns the prompt and its continuation, using up to the latest 256 characters for each prediction. Lower positive temperatures favor more likely characters. Higher temperatures give less likely characters more chances to appear. The notebook compares `0.5`, `0.8`, `1.0`, and `1.2` with the same prompt. Sampling and training are stochastic, so results vary between runs.

For the author's design decisions, reading list, and implementation notes, see the [MiniLLM development notes](https://app.notion.com/p/Documentation-of-MiniLLM-37674670f322805a886dec464549bf32?source=copy_link).
