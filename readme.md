# Word2Vec

This work presents pure Numpy implementation of Word2Vec without using any other machine learnign libraries.
As a trainig dataset was used classical approach with text8 data.

### Functionality

* **Skip-Gram Architecture:** Learns word representations by predicting surrounding context words from a central target word using a sliding window.
* **Negative Sampling (SGNS):** Optimizes training by transforming the problem into binary classification, updating weights for the true context word and a small set of random "noise" words.
* **Manual Forward & Backward Passes:** Explicitly calculates dot products, sigmoid activations, and binary cross-entropy loss, alongside manual gradient derivations (no auto-grad).
* **Custom SGD Optimizer:** Manually updates the input and output embedding matrices using the derived gradients and a set learning rate.
* **Automated Data Pipeline:** Uses built-in Python libraries to automatically download, extract, and tokenize a slice of the standard Text8 corpus.
* **Cosine Similarity Evaluation:** Includes a built-in utility to test embedding quality by finding the closest semantic neighbors for any given word post-training.
  
##### Example output

Output for 5 training ephochs:
Words most similar to 'one':
  \- nine: 0.8463
  \- best: 0.8233
  \- chinese: 0.8212
  \- eight: 0.8163
  \- century: 0.7895