# 🔍 Explainable Transformer (Encoder + Decoder)

This project demonstrates how a **Transformer model works step-by-step** using a modular and fully explainable implementation in PyTorch.

Unlike typical implementations, this project prints the **internal working of each component**, making it ideal for:

* 🎓 Learning Transformers deeply
* 🧠 Understanding attention mechanisms
* 🎤 Viva / Seminar demonstrations
* 💡 Educational AI projects

---

## 🚀 Features

* ✅ Modular architecture (each component in separate file)
* ✅ Encoder + Decoder implementation
* ✅ Step-by-step debug outputs
* ✅ Real tensor values printed at each stage
* ✅ Easy to run locally

---

## 🧩 Project Structure

```
transformer_debug/
│
├── 01_embedding.py
├── 02_positional_encoding.py
├── 03_self_attention.py
├── 04_multi_head_attention.py
├── 05_add_norm.py
├── 06_feed_forward.py
├── 07_encoder_block.py
├── 08_masked_attention.py
├── 09_cross_attention.py
├── 10_decoder_block.py
├── 11_output_projection.py
└── 12_full_transformer.py
```

---

## 🧠 Transformer Architecture

```
Encoder:
Input → Embedding → Positional Encoding → 
Self-Attention → Add & Norm → Feed Forward → Add & Norm

Decoder:
Output Input → Embedding → Positional Encoding →
Masked Self-Attention → Add & Norm →
Encoder-Decoder Attention → Add & Norm →
Feed Forward → Add & Norm →
Linear → Softmax → Output
```

---

## ⚙️ Setup Instructions

### 1. Create Virtual Environment

```bash
python3 -m venv venv
source venv/bin/activate
```

### 2. Install Dependencies

```bash
pip install torch
```

### 3. Run the Project

```bash
python 12_full_transformer.py
```

---

## 🖥️ Sample Output

```
[EMBEDDING] Converting tokens to vectors...
[POSITIONAL ENCODING] Adding position info...
[SELF-ATTENTION] Computing Q, K, V...
[ATTENTION SCORES] Calculating similarity...
[SOFTMAX] Normalizing weights...
[ADD & NORM] Applying residual connection...
[FEED FORWARD] Transforming features...
[DECODER] Generating output...
```

---

## 🎯 Learning Outcome

By running this project, you will understand:

* 🔹 How embeddings represent words
* 🔹 Why positional encoding is needed
* 🔹 How self-attention works internally
* 🔹 Multi-head attention behavior
* 🔹 Encoder vs Decoder roles
* 🔹 Masked attention in sequence generation

---

## 💡 Future Improvements

* 🎨 Attention heatmap visualization
* 🖥️ GUI-based step viewer
* 📊 Training on real dataset
* 🤖 Mini chatbot using this transformer

---

## 👨‍💻 Author

**Manikandan K**

---

## ⭐ If you like this project

Give it a ⭐ on GitHub and share with others!
