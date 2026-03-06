import numpy as np
import urllib.request
import zipfile
import os

# definition of the classic sigmoid function
def sigmoid(x):
    x = np.clip(x, -500, 500) # Prevent overflow
    return 1.0 / (1.0 + np.exp(-x))

class Word2VecSGNS:
    def __init__(self, vocab_size, embed_dim, learning_rate=0.05):
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.lr = learning_rate
# weigh initialization
        self.W_in = np.random.uniform(-0.5/embed_dim, 0.5/embed_dim, (vocab_size, embed_dim))
        self.W_out = np.random.uniform(-0.5/embed_dim, 0.5/embed_dim, (vocab_size, embed_dim))

    def train_step(self, target_id, context_id, negative_ids):
#forward pass
        u_t = self.W_in[target_id]
        v_c = self.W_out[context_id]
        v_n = self.W_out[negative_ids]

        score_c = np.dot(u_t, v_c)
        score_n = np.dot(v_n, u_t)

        prob_c = sigmoid(score_c)
        prob_n = sigmoid(score_n)

#gradients
        err_c = prob_c - 1.0
        err_n = prob_n

        grad_v_c = err_c * u_t
        grad_v_n = np.outer(err_n, u_t)
        grad_u_t = err_c * v_c + np.dot(err_n, v_n)

#updating parameters
        self.W_in[target_id] -= self.lr * grad_u_t
        self.W_out[context_id] -= self.lr * grad_v_c
        self.W_out[negative_ids] -= self.lr * grad_v_n

#loss calculatin
        loss = -np.log(prob_c + 1e-10) - np.sum(np.log(1.0 - prob_n + 1e-10))
        return loss

# downloading dataset and preprocessing it
def load_text8_slice(num_words=50000):
    """Downloads the Text8 dataset and returns a small slice of it."""
    url = "http://mattmahoney.net/dc/text8.zip"
    filepath = "text8.zip"
    
    if not os.path.exists(filepath):
        print("Downloading Text8 dataset")
        urllib.request.urlretrieve(url, filepath)
        
    print("Extracting data")
# reading the text8 file
    with zipfile.ZipFile(filepath) as f:
        text = f.read('text8').decode('utf-8')
        
#split into words 
    words = text.split()[:num_words]
    
# creating chunks for sliding window
    chunk_size = 20
    corpus = [" ".join(words[i:i + chunk_size]) for i in range(0, len(words), chunk_size)]
    
    print(f"Successfully loaded {len(words)} words into {len(corpus)} chunks.")
    return corpus

def preprocess(corpus):
    words = []
    for sentence in corpus:
        words.extend(sentence.lower().split())
    
    vocab = list(set(words))
    word2id = {w: i for i, w in enumerate(vocab)}
    id2word = {i: w for i, w in enumerate(vocab)}
    
    tokenized_corpus = [[word2id[w] for w in sentence.lower().split()] for sentence in corpus]
    return tokenized_corpus, word2id, id2word, len(vocab)

# training loop
def train():
    real_corpus = load_text8_slice(num_words=50000)
    tokenized_corpus, word2id, id2word, vocab_size = preprocess(real_corpus)
    
    print(f"Vocabulary Size: {vocab_size} unique words")
    
# hyperparameters tuning, using stamdard values for this text size and vocab size 
    embed_dim = 50      
    window_size = 2
    num_negatives = 5
    epochs = 10
    
    model = Word2VecSGNS(vocab_size, embed_dim, learning_rate=0.05)
    
    print("Starting training")
    for epoch in range(epochs):
        total_loss = 0
        pair_count = 0
        
        for sentence in tokenized_corpus:
            for i, target_id in enumerate(sentence):
# sliding window
                start = max(0, i - window_size)
                end = min(len(sentence), i + window_size + 1)
                
                for j in range(start, end):
                    if i != j: 
                        context_id = sentence[j]
# generate negative samples 
                        available_negatives = [vid for vid in range(vocab_size) if vid != target_id and vid != context_id]
                        negative_ids = np.random.choice(available_negatives, size=num_negatives, replace=False)
                        
                        loss = model.train_step(target_id, context_id, negative_ids)
                        total_loss += loss
                        pair_count += 1
                        
        print(f"Epoch {epoch + 1:>2}/{epochs} | Average Loss: {total_loss / pair_count:.4f}")
            
    return model, word2id, id2word

# evaluatinon to get words simeilarity
def get_similar_words(model, word, word2id, id2word, top_n=5):
    if word not in word2id:
        return "Word not in vocabulary."
    
    target_vec = model.W_in[word2id[word]]
    similarities = {}
    
    for i in range(model.vocab_size):
        if i == word2id[word]: 
            continue
        vec = model.W_in[i]
# calculating cosine similarity
        cos_sim = np.dot(target_vec, vec) / (np.linalg.norm(target_vec) * np.linalg.norm(vec))
        similarities[id2word[i]] = cos_sim
        
# sort by highest similarity
    sorted_sims = sorted(similarities.items(), key=lambda x: x[1], reverse=True)
    return sorted_sims[:top_n]


if __name__ == "__main__":
    trained_model, w2id, id2w = train()
    
    print("\nTraining complete. Testing similarities:")

    test_words = [ "one", "city", "woman"] 
    for w in test_words:
        sims = get_similar_words(trained_model, w, w2id, id2w)
        print(f"\nWords most similar to '{w}':")
        for sim_word, score in sims:
            print(f"  - {sim_word}: {score:.4f}")