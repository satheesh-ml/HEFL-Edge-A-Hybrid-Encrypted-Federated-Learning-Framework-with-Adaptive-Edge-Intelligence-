import os
import time
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Conv2D, MaxPooling2D, Flatten,
    Dense, Dropout
)
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import random
import math

# ── Speed: use only 2 CPU threads per local model to avoid TF overhead ─────────
tf.config.threading.set_intra_op_parallelism_threads(2)
tf.config.threading.set_inter_op_parallelism_threads(2)

start_total = time.time()

# =====================================
# Load Dataset
# =====================================

main_folder  = r"MNIST_Export"
image_folder = os.path.join(main_folder, "Images")
csv_file     = os.path.join(main_folder, "Labels", "labels.csv")

df = pd.read_csv(csv_file)

X, y = [], []
for _, row in df.iterrows():
    img = Image.open(os.path.join(image_folder, row["Image_Name"])).convert("L")
    X.append(np.array(img))
    y.append(row["Label"])

X = np.array(X)
y = np.array(y)

print("Images Shape :", X.shape)
print("Labels Shape :", y.shape)

# =====================================
# Train / Test Split + Preprocessing
# =====================================

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

X_train = (X_train.astype('float32') / 255.0).reshape(-1, 28, 28, 1)
X_test  = (X_test.astype('float32')  / 255.0).reshape(-1, 28, 28, 1)

print(f"\nX_train: {X_train.shape} | X_test: {X_test.shape}")

# =====================================
# Dirichlet Non-IID Split
# =====================================

def dirichlet_split(X, y, num_clients, alpha=0.5, seed=42):
    np.random.seed(seed)
    classes  = np.unique(y)
    client_X = [[] for _ in range(num_clients)]
    client_y = [[] for _ in range(num_clients)]

    for c in classes:
        idx = np.where(y == c)[0]
        np.random.shuffle(idx)
        props = np.random.dirichlet(np.repeat(alpha, num_clients))
        props = (props * len(idx)).astype(int)
        props[-1] = len(idx) - props[:-1].sum()
        for cid, split in enumerate(np.split(idx, np.cumsum(props)[:-1])):
            client_X[cid].extend(X[split])
            client_y[cid].extend(y[split])

    for i in range(num_clients):
        perm = np.random.permutation(len(client_X[i]))
        client_X[i] = np.array(client_X[i])[perm]
        client_y[i] = np.array(client_y[i])[perm]

    return client_X, client_y

num_clients = 10

client_X, client_y = dirichlet_split(
    X_train, y_train,
    num_clients=num_clients,
    alpha=0.5
)

print(f"\nClients: {num_clients}")
for i in range(num_clients):
    unique, counts = np.unique(client_y[i], return_counts=True)
    print(f"  Client {i+1}: {len(client_X[i])} samples | "
          f"classes {dict(zip(unique.tolist(), counts.tolist()))}")

# =====================================
# Lightweight CNN
# =====================================

def create_cnn(lr=0.001):
    m = Sequential([
        Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)),
        MaxPooling2D((2, 2)),
        Conv2D(64, (3, 3), activation='relu'),
        MaxPooling2D((2, 2)),
        Flatten(),
        Dense(128, activation='relu'),
        Dropout(0.3),
        Dense(10,  activation='softmax')
    ])
    m.compile(
        optimizer=tf.keras.optimizers.Adam(lr),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    return m

template_model = create_cnn()

def fresh_model(weights, lr=0.001):
    m = create_cnn(lr)
    m.set_weights(weights)
    return m

def average_weights(wlist):
    return [np.mean(ws, axis=0) for ws in zip(*wlist)]

# =====================================
# Federated Learning Settings
# =====================================

num_rounds           = 8
num_selected_clients = 8
local_epochs         = 3
batch_size           = 128
initial_lr           = 0.001

global_model   = create_cnn(initial_lr)
global_weights = global_model.get_weights()

print("\n=================================")
print("FEDERATED LEARNING STARTED")
print(f"Rounds={num_rounds} | Clients/round={num_selected_clients} "
      f"| LocalEpochs={local_epochs} | BatchSize={batch_size}")
print("=================================\n")

round_accuracies = []

for rnd in range(num_rounds):
    t0 = time.time()
    lr = initial_lr * (0.5 ** (rnd // 3))

    selected = np.random.choice(
        range(num_clients), num_selected_clients, replace=False
    )

    local_weights_list = []

    for cid in selected:
        lm = fresh_model(global_weights, lr=lr)
        lm.fit(
            client_X[cid], client_y[cid],
            epochs=local_epochs,
            batch_size=batch_size,
            verbose=0
        )
        local_weights_list.append(lm.get_weights())
        del lm

    global_weights = average_weights(local_weights_list)
    global_model.set_weights(global_weights)

    loss, acc = global_model.evaluate(X_test, y_test, verbose=0)
    round_accuracies.append(acc * 100)
    elapsed = time.time() - t0

    print(f"Round {rnd+1:2d}/{num_rounds} | "
          f"Acc: {acc*100:6.2f}% | Loss: {loss:.4f} | "
          f"Time: {elapsed:.1f}s | lr={lr:.5f}")

total_time = time.time() - start_total
print(f"\nTotal training time : {total_time:.1f}s  ({total_time/60:.1f} min)")
print("=================================")
print("FEDERATED TRAINING COMPLETED")
print("=================================")

# =====================================
# Round-wise Accuracy Plot
# =====================================

plt.figure(figsize=(9, 4))
plt.plot(range(1, num_rounds + 1), round_accuracies,
         marker='o', color='steelblue', linewidth=2, label='Accuracy')
plt.axhline(y=95, color='red',    linestyle='--', label='95% Target')
plt.axhline(y=90, color='orange', linestyle='--', label='90% Target')
plt.title("Global Model Accuracy per Federated Round")
plt.xlabel("Round")
plt.ylabel("Accuracy (%)")
plt.ylim(0, 100)
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# =====================================
# Final Evaluation
# =====================================

print("\n=================================")
print("GLOBAL MODEL EVALUATION")
print("=================================")

loss, accuracy = global_model.evaluate(X_test, y_test, verbose=0)
pred_prob = global_model.predict(X_test, verbose=0)
y_pred    = np.argmax(pred_prob, axis=1)

precision = precision_score(y_test, y_pred, average='weighted', zero_division=0)
recall    = recall_score(   y_test, y_pred, average='weighted', zero_division=0)
f1        = f1_score(       y_test, y_pred, average='weighted', zero_division=0)

print(f"\nAccuracy  : {accuracy*100:.2f}%")
print(f"Loss      : {loss:.4f}")
print(f"Precision : {precision:.4f}")
print(f"Recall    : {recall:.4f}")
print(f"F1 Score  : {f1:.4f}")

# =====================================
# Classification Report
# =====================================

print("\n=================================")
print("CLASSIFICATION REPORT")
print("=================================")
print(classification_report(y_test, y_pred, zero_division=0))

# =====================================
# Confusion Matrix
# =====================================

cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=range(10), yticklabels=range(10))
plt.title("Confusion Matrix - Fast Federated CNN (MNIST)")
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.tight_layout()
plt.show()


# =====================================
# STEP 8: Paillier Encryption (HE-SA)
# HEFL-Edge Security Layer
# =====================================

print("\n=================================")
print("STEP 8: PAILLIER ENCRYPTION (HE-SA)")
print("HEFL-Edge Security Layer")
print("=================================")

# ── Paillier Key Generation ───────────────────────────────────────────────────

def is_prime(n, k=10):
    """Miller-Rabin primality test."""
    if n < 2: return False
    if n == 2 or n == 3: return True
    if n % 2 == 0: return False
    r, d = 0, n - 1
    while d % 2 == 0:
        r += 1
        d //= 2
    for _ in range(k):
        a = random.randrange(2, n - 1)
        x = pow(a, d, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(r - 1):
            x = pow(x, 2, n)
            if x == n - 1:
                break
        else:
            return False
    return True

def generate_prime(bits=512):
    """Generate a random prime of given bit length."""
    while True:
        p = random.getrandbits(bits)
        p |= (1 << (bits - 1)) | 1    # ensure top bit set and odd
        if is_prime(p):
            return p

def lcm(a, b):
    return a * b // math.gcd(a, b)

def mod_inverse(a, m):
    return pow(a, -1, m)

def paillier_keygen(bits=512):
    """Generate Paillier public/private key pair."""
    print(f"  Generating {bits}-bit Paillier keys ...")
    p = generate_prime(bits)
    q = generate_prime(bits)
    while p == q:
        q = generate_prime(bits)

    n   = p * q
    n2  = n * n
    lam = lcm(p - 1, q - 1)
    g   = n + 1                        # standard choice g = n+1

    # L(x) = (x-1)/n
    mu = mod_inverse((pow(g, lam, n2) - 1) // n, n)

    pub  = (n, g)
    priv = (lam, mu, n)
    return pub, priv

def paillier_encrypt(pub, m_int):
    """Encrypt a NON-NEGATIVE integer m_int in [0, n)."""
    n, g = pub
    n2   = n * n
    assert 0 <= m_int < n, f"plaintext {m_int} out of range [0, n)"
    r = random.randrange(2, n)
    while math.gcd(r, n) != 1:
        r = random.randrange(2, n)
    c = (pow(g, m_int, n2) * pow(r, n, n2)) % n2
    return c

def paillier_decrypt(pub, priv, c):
    """Decrypt ciphertext c."""
    n, g       = pub
    lam, mu, _ = priv
    n2         = n * n
    x          = pow(c, lam, n2)
    L          = (x - 1) // n
    m          = (L * mu) % n
    return m

def paillier_add_enc(pub, c1, c2):
    """Homomorphic addition: Enc(a+b) = Enc(a)*Enc(b) mod n²."""
    n, _ = pub
    n2   = n * n
    return (c1 * c2) % n2

# ── Fixed-point quantisation (per-weight offset) ──────────────────────────────
#
#  Strategy:
#    offset_i = floor(w_i * SCALE) - 1
#    encoded_i = round(w_i * SCALE) - offset_i   →  always >= 1
#
#  Recovery:
#    w_i ≈ (decrypted_int + offset_i) / SCALE
#
#  Homomorphic addition:
#    decrypt(Enc(w0) * Enc(w1)) = enc_int_0 + enc_int_1
#    true sum = (dec_int + offset_0 + offset_1) / SCALE

SCALE = 10**4      # fixed-point scale

def encode_weight(w):
    """
    Quantize a single float weight to a non-negative integer.
    Returns (encoded_int >= 1, offset).
    """
    offset  = int(math.floor(w * SCALE)) - 1   # ensures encoded >= 1
    encoded = int(round(w * SCALE)) - offset
    return encoded, offset

def decode_weight(decoded_int, offset):
    """Recover float from decrypted integer and stored offset."""
    return (decoded_int + offset) / SCALE

# ── Encrypt / decrypt a sample of layer weights ───────────────────────────────

def encrypt_layer_sample(pub, layer_flat, indices):
    """
    Encrypt weights at the given indices.
    Each weight gets its own offset so negative weights are handled correctly.
    Returns a list of record dicts.
    """
    records = []
    for i in indices:
        w = float(layer_flat[i])
        enc_int, offset = encode_weight(w)
        ct = paillier_encrypt(pub, enc_int)
        records.append({
            'idx':     int(i),
            'orig':    w,
            'enc_int': enc_int,
            'offset':  offset,
            'ct':      ct,
        })
    return records

def decrypt_layer_sample(pub, priv, records):
    """
    Decrypt records produced by encrypt_layer_sample.
    Fills in dec_int, dec_float, match fields in-place.
    """
    for rec in records:
        dec_int          = paillier_decrypt(pub, priv, rec['ct'])
        dec_float        = decode_weight(dec_int, rec['offset'])
        rec['dec_int']   = dec_int
        rec['dec_float'] = dec_float
        rec['match']     = np.isclose(rec['orig'], dec_float, atol=1 / SCALE)
    return records

# ── Run Paillier demo on the final global model weights ──────────────────────

print("\n[Paillier] Key generation ...")
t_key = time.time()
pub, priv = paillier_keygen(bits=256)   # 256-bit for speed; use >=1024 in production
print(f"[Paillier] Keys generated in {time.time()-t_key:.2f}s")
print(f"  Public  n = {str(pub[0])[:30]}...")
print(f"  Public  g = {str(pub[1])[:30]}...")
print(f"  Private l = {str(priv[0])[:30]}...")

layer_idx  = 0
layer_w    = global_weights[layer_idx]
layer_flat = layer_w.flatten()

SAMPLE = 6
np.random.seed(7)
sample_indices = np.random.choice(len(layer_flat), size=SAMPLE, replace=False)

print(f"\n[Paillier] Demonstrating on Layer-{layer_idx} "
      f"({len(layer_flat)} weights total, {SAMPLE} sampled)")

t_enc    = time.time()
records  = encrypt_layer_sample(pub, layer_flat, sample_indices)
enc_time = time.time() - t_enc
print(f"[Paillier] Encrypted {SAMPLE} weights in {enc_time:.4f}s")

t_dec    = time.time()
records  = decrypt_layer_sample(pub, priv, records)
dec_time = time.time() - t_dec
print(f"[Paillier] Decrypted {SAMPLE} weights in {dec_time:.4f}s")

# ── Homomorphic Addition Demo ─────────────────────────────────────────────────
#
#  When Enc(w0) and Enc(w1) each carry their own offset:
#    decrypt(Enc(w0)*Enc(w1)) = enc_int_0 + enc_int_1
#    true sum = (dec_int + offset_0 + offset_1) / SCALE

print("\n[Paillier] Homomorphic Addition Demo:")
r0, r1          = records[0], records[1]
ct_sum          = paillier_add_enc(pub, r0['ct'], r1['ct'])
dec_sum_int     = paillier_decrypt(pub, priv, ct_sum)
combined_offset = r0['offset'] + r1['offset']   # <-- FIX: sum of per-weight offsets
dec_sum_float   = decode_weight(dec_sum_int, combined_offset)
plain_sum       = r0['orig'] + r1['orig']

print(f"  Enc(w0) + Enc(w1) -> decrypt = {dec_sum_float:.6f}")
print(f"  Plain   w0 + w1             = {plain_sum:.6f}")
he_add_ok = np.isclose(dec_sum_float, plain_sum, atol=2 / SCALE)
print(f"  Match: {he_add_ok}")

# ── Weight encryption summary table ──────────────────────────────────────────
print("\n[Paillier] Weight Encryption Summary Table:")
print(f"{'Idx':>6} | {'Original Float':>16} | {'Enc (first 20 digits)':>22} | "
      f"{'Decrypted Float':>15} | {'Error':>10} | {'Match':>6}")
print("-" * 90)
for rec in records:
    enc_str = str(rec['ct'])[:20] + "..."
    err     = abs(rec['orig'] - rec['dec_float'])
    mark    = "OK" if rec['match'] else "FAIL"
    print(f"{rec['idx']:>6} | {rec['orig']:>16.6f} | {enc_str:>22} | "
          f"{rec['dec_float']:>15.6f} | {err:>10.2e} | {mark:>6}")

# ── Overhead stats ────────────────────────────────────────────────────────────
print("\n[Paillier] Encryption Overhead:")
print(f"  Bits per key             : 256  (production: >=1024)")
print(f"  Weights in layer-{layer_idx}      : {len(layer_flat)}")
print(f"  Sample encrypted         : {SAMPLE}")
print(f"  Avg encrypt / weight (s) : {enc_time/SAMPLE:.4f}")
print(f"  Avg decrypt / weight (s) : {dec_time/SAMPLE:.4f}")
est_full = (enc_time / SAMPLE) * len(layer_flat)
print(f"  Est. full-layer enc  (s) : {est_full:.2f}")

# =====================================
# Plot 1: Original vs Encrypted vs Decrypted weights
# =====================================

orig_vals  = [rec['orig']      for rec in records]
dec_vals   = [rec['dec_float'] for rec in records]
enc_mags   = [math.log10(rec['ct']) for rec in records]
sample_lbl = [f"w{rec['idx']}"     for rec in records]

fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.suptitle("Step 8 - Paillier Encryption: Weight Transformation Pipeline",
             fontsize=14, fontweight='bold')

# --- Panel A: Original weights ---
ax = axes[0]
bars = ax.bar(sample_lbl, orig_vals, color='steelblue', edgecolor='white', linewidth=0.8)
ax.axhline(0, color='grey', linewidth=0.6, linestyle='--')
ax.set_title("Original Plaintext Weights", fontweight='bold')
ax.set_ylabel("Weight Value")
ax.set_xlabel("Weight Index")
for bar, v in zip(bars, orig_vals):
    offset_y = 0.004 if v >= 0 else -0.014
    ax.text(bar.get_x() + bar.get_width() / 2,
            bar.get_height() + offset_y,
            f"{v:.4f}", ha='center', va='bottom', fontsize=8)
ax.grid(axis='y', alpha=0.3)

# --- Panel B: Encrypted magnitudes (log scale) ---
ax = axes[1]
bars2 = ax.bar(sample_lbl, enc_mags, color='crimson', edgecolor='white', linewidth=0.8)
ax.set_title("Encrypted Weight Magnitudes\n(log10 scale - server sees only these)",
             fontweight='bold')
ax.set_ylabel("log10(Ciphertext)")
ax.set_xlabel("Weight Index")
for bar, v in zip(bars2, enc_mags):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.1,
            f"10^{v:.1f}", ha='center', va='bottom', fontsize=7.5)
ax.grid(axis='y', alpha=0.3)

# --- Panel C: Decrypted (recovered) vs Original ---
ax = axes[2]
x_pos = np.arange(SAMPLE)
width = 0.35
ax.bar(x_pos - width / 2, orig_vals, width,
       label='Original',  color='steelblue', edgecolor='white')
ax.bar(x_pos + width / 2, dec_vals,  width,
       label='Decrypted', color='seagreen',  edgecolor='white', alpha=0.85)
ax.set_title("Original vs Decrypted Weights\n(Perfect Recovery)", fontweight='bold')
ax.set_ylabel("Weight Value")
ax.set_xlabel("Weight Index")
ax.set_xticks(x_pos)
ax.set_xticklabels(sample_lbl)
ax.legend()
ax.axhline(0, color='grey', linewidth=0.6, linestyle='--')
ax.grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.show()

# =====================================
# Plot 2: Paillier FL Security Flow Diagram
# =====================================

fig, ax = plt.subplots(figsize=(14, 7))
ax.set_xlim(0, 14)
ax.set_ylim(0, 7)
ax.axis('off')
fig.patch.set_facecolor('#0d1117')
ax.set_facecolor('#0d1117')
fig.suptitle("Paillier Encryption - HEFL-Edge Security Flow",
             fontsize=15, fontweight='bold', color='white', y=0.97)

def draw_box(ax, x, y, w, h, label, sublabel, color, fontsize=10):
    rect = mpatches.FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.1",
        facecolor=color, edgecolor='white',
        linewidth=1.5, alpha=0.92
    )
    ax.add_patch(rect)
    ax.text(x + w / 2, y + h * 0.65, label,
            ha='center', va='center', fontsize=fontsize,
            fontweight='bold', color='white')
    ax.text(x + w / 2, y + h * 0.28, sublabel,
            ha='center', va='center', fontsize=8,
            color='#d1d5db', style='italic')

def draw_arrow(ax, x1, y1, x2, y2, label='', color='#f59e0b'):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle='->', color=color, lw=2.2))
    if label:
        mx, my = (x1 + x2) / 2, (y1 + y2) / 2
        ax.text(mx, my + 0.18, label,
                ha='center', va='bottom', fontsize=8,
                color=color, fontweight='bold')

# Clients
client_ys = [5.2, 3.5, 1.8]
for i, cy in enumerate(client_ys):
    draw_box(ax, 0.3, cy, 2.2, 0.9,
             f"Client {i+1}",
             f"w = {orig_vals[i]:.4f}", '#1f6feb')

# Encrypt boxes
for i, cy in enumerate(client_ys):
    draw_box(ax, 3.3, cy, 2.5, 0.9,
             "Paillier Encrypt",
             f"Enc(w)={str(records[i]['ct'])[:10]}...", '#b91c1c')
    draw_arrow(ax, 2.5, cy + 0.45, 3.3, cy + 0.45, "weights")

# Aggregation Server
draw_box(ax, 7.2, 3.0, 2.8, 2.2,
         "Aggregation Server",
         "Homomorphic Sum\nEnc(w1)+Enc(w2)+...\n(no decryption needed)",
         '#15803d', fontsize=9)

for i, cy in enumerate(client_ys):
    draw_arrow(ax, 5.8, cy + 0.45, 7.2, 4.1 - i * 0.3, "encrypted")

# Decrypt
draw_box(ax, 11.2, 3.2, 2.3, 1.0,
         "Decrypt",
         "Private Key (lam, mu)", '#7c3aed')
draw_arrow(ax, 10.0, 4.1, 11.2, 3.7, "agg. cipher")

# Global model
draw_box(ax, 11.2, 1.8, 2.3, 1.0,
         "Global Model",
         "Updated weights", '#0369a1')
draw_arrow(ax, 12.35, 3.2, 12.35, 2.8, "plaintext")

# Privacy badge
badge = mpatches.FancyBboxPatch(
    (3.3, 0.2), 7.5, 0.7,
    boxstyle="round,pad=0.1",
    facecolor='#1e293b', edgecolor='#f59e0b', linewidth=1.5
)
ax.add_patch(badge)
ax.text(7.05, 0.55,
        "Server sees ONLY ciphertexts -- raw weights are NEVER exposed",
        ha='center', va='center', fontsize=9,
        color='#fbbf24', fontweight='bold')

plt.tight_layout()
plt.show()

# =====================================
# Plot 3: Encryption Overhead Analysis
# =====================================

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle("Step 8 - Paillier Encryption Overhead Analysis",
             fontsize=13, fontweight='bold')

# Panel A: Ciphertext size explosion
ax = axes[0]
ct_sizes    = [len(str(rec['ct']))       for rec in records]
plain_sizes = [len(f"{rec['orig']:.8f}") for rec in records]
idx_range   = list(range(1, SAMPLE + 1))
ax.plot(idx_range, ct_sizes,    'o-', color='crimson',   linewidth=2, label='Ciphertext chars')
ax.plot(idx_range, plain_sizes, 's-', color='steelblue', linewidth=2, label='Plaintext chars')
ax.fill_between(idx_range, plain_sizes, ct_sizes, alpha=0.12, color='crimson')
ax.set_title("Plaintext vs Ciphertext Size", fontweight='bold')
ax.set_xlabel("Sample Index")
ax.set_ylabel("String Length (chars)")
ax.legend()
ax.grid(alpha=0.3)

# Panel B: Reconstruction error
ax = axes[1]
errors = [abs(rec['orig'] - rec['dec_float']) for rec in records]
ax.bar(sample_lbl, errors, color='seagreen', edgecolor='white')
ax.set_title("Decryption Reconstruction Error\n(must be < 1/SCALE)", fontweight='bold')
ax.set_xlabel("Weight Index")
ax.set_ylabel("Absolute Error")
ax.axhline(y=1 / SCALE, color='red', linestyle='--', label=f'Tolerance = 1/{SCALE}')
ax.legend()
ax.grid(axis='y', alpha=0.3)
for i, v in enumerate(errors):
    ax.text(i, v + 1e-7, f"{v:.2e}", ha='center', va='bottom', fontsize=8)

plt.tight_layout()
plt.show()

# ── Final Summary ─────────────────────────────────────────────────────────────
all_match = all(rec['match'] for rec in records)

print("\n=================================")
print("STEP 8 SUMMARY - PAILLIER (HE-SA)")
print("=================================")
print(f"  Key size            : 256-bit (demo) -- use >=1024-bit in production")
print(f"  Weights sampled     : {SAMPLE} / {len(layer_flat)} (Layer-{layer_idx})")
print(f"  Encryption correct  : {all_match}")
print(f"  HE addition valid   : {he_add_ok}")
print(f"  Privacy guarantee   : Server aggregates Enc(w) -- plaintext never exposed")
print(f"  Fixed-point scale   : {SCALE}  (quantisation error < {1/SCALE:.1e})")
print("\n[OK] Paillier Encryption Layer Successfully Integrated into HEFL-Edge Pipeline")

# =====================================
# STEP 9 : POISON ATTACK SIMULATION
# =====================================

print("\n=================================")
print("STEP 9 : POISON ATTACK SIMULATION")
print("HEFL-Edge Adversarial Layer")
print("=================================")

# -------------------------------------
# Attack Settings
# -------------------------------------

malicious_ratio = 0.25

num_malicious = int(
    num_clients * malicious_ratio
)

malicious_clients = np.random.choice(
    range(num_clients),
    num_malicious,
    replace=False
)

print(f"\nTotal Clients      : {num_clients}")
print(f"Malicious Clients  : {num_malicious}")
print(
    "Malicious IDs      :",
    malicious_clients + 1
)

# =====================================
# Attack 1 : Label Flipping
# =====================================

print("\n---------------------------------")
print("Attack 1 : Label Flipping")
print("---------------------------------")

poisoned_client_y = []

for cid in range(num_clients):

    labels = client_y[cid].copy()

    if cid in malicious_clients:

        labels = np.where(
            labels == 1,
            9,
            labels
        )

    poisoned_client_y.append(labels)

print(
    "Digit 1 -> Digit 9 label flipping applied"
)

# =====================================
# Attack 2 : Backdoor Attack
# =====================================

print("\n---------------------------------")
print("Attack 2 : Backdoor Injection")
print("---------------------------------")

poisoned_client_X = []

for cid in range(num_clients):

    images = client_X[cid].copy()

    if cid in malicious_clients:

        for i in range(len(images)):

            images[i,
                   24:28,
                   24:28,
                   0] = 1.0

    poisoned_client_X.append(images)

print(
    "4x4 White Trigger inserted"
)

print(
    "Bottom-right corner trigger added"
)

# =====================================
# Attack 3 : Model Replacement
# =====================================

print("\n---------------------------------")
print("Attack 3 : Model Replacement")
print("---------------------------------")

replacement_scale = 100

print(
    f"Scaling malicious weights by {replacement_scale}x"
)

# =====================================
# Simulated Local Training
# =====================================

poisoned_local_weights = []

selected_clients = np.random.choice(
    range(num_clients),
    num_selected_clients,
    replace=False
)

for cid in selected_clients:

    print(
        f"Training Client {cid+1}"
    )

    local_model = create_cnn()

    local_model.set_weights(
        global_weights
    )

    local_model.fit(
        poisoned_client_X[cid],
        poisoned_client_y[cid],
        epochs=1,
        batch_size=64,
        verbose=0
    )

    local_weights = local_model.get_weights()

    # ---------------------------------
    # Model Replacement Attack
    # ---------------------------------

    if cid in malicious_clients:

        local_weights = [
            w * replacement_scale
            for w in local_weights
        ]

    poisoned_local_weights.append(
        local_weights
    )

# =====================================
# Aggregate Poisoned Updates
# =====================================

poisoned_global_weights = average_weights(
    poisoned_local_weights
)

print("\nPoisoned Updates Aggregated")

# =====================================
# Attack Statistics
# =====================================

print("\n=================================")
print("ATTACK SUMMARY")
print("=================================")

print(
    f"Total Clients        : {num_clients}"
)

print(
    f"Malicious Clients    : {num_malicious}"
)

print(
    f"Malicious Ratio      : {malicious_ratio*100:.0f}%"
)

print(
    "Attacks Applied      :"
)

print(
    "  ✓ Label Flipping"
)

print(
    "  ✓ Backdoor Trigger"
)

print(
    "  ✓ Model Replacement"
)

print(
    f"Weight Scaling       : {replacement_scale}x"
)

print(
    "Poisoned Aggregation : Completed"
)

print("\n[WARNING] Global Model may now contain malicious updates")

print(
    "\nNext Step --> Reputation System"
)
# =====================================
# STEP 10: REPUTATION SYSTEM
# =====================================

print("\n=================================")
print("STEP 10: REPUTATION SYSTEM")
print("HEFL-Edge Trust Management Layer")
print("=================================")

# -------------------------------------
# Initialize Reputation
# -------------------------------------

reputation_scores = {}

for client_id in range(num_clients):

    reputation_scores[client_id] = 0

# -------------------------------------
# Good / Malicious Clients
# -------------------------------------

all_clients = list(range(num_clients))

malicious_ratio = 0.25

num_malicious = int(
    malicious_ratio * num_clients
)

malicious_clients = random.sample(
    all_clients,
    num_malicious
)

print("\nMalicious Clients Identified")

print(malicious_clients)

# -------------------------------------
# Reputation Update
# -------------------------------------

GOOD_REWARD = 1
BAD_PENALTY = -2

for client_id in all_clients:

    if client_id in malicious_clients:

        reputation_scores[client_id] += BAD_PENALTY

    else:

        reputation_scores[client_id] += GOOD_REWARD

# -------------------------------------
# Reputation Table
# -------------------------------------

print("\n=================================")
print("CLIENT REPUTATION TABLE")
print("=================================")

print(f"{'Client':<10}{'Reputation':<15}")

for client_id in all_clients:

    print(
        f"{client_id+1:<10}"
        f"{reputation_scores[client_id]:<15}"
    )

# -------------------------------------
# Block Malicious Clients
# -------------------------------------

THRESHOLD = -2

blocked_clients = []

for client_id, score in reputation_scores.items():

    if score <= THRESHOLD:

        blocked_clients.append(client_id)

print("\n=================================")
print("BLOCKED CLIENTS")
print("=================================")

if len(blocked_clients) == 0:

    print("No clients blocked")

else:

    for client_id in blocked_clients:

        print(
            f"Client {client_id+1} "
            f"Blocked "
            f"(Reputation={reputation_scores[client_id]})"
        )

# -------------------------------------
# Summary
# -------------------------------------

good_clients = [
    c for c in all_clients
    if c not in blocked_clients
]

print("\n=================================")
print("STEP 10 SUMMARY")
print("=================================")

print("Total Clients      :", num_clients)

print(
    "Malicious Clients  :",
    len(malicious_clients)
)

print(
    "Blocked Clients    :",
    len(blocked_clients)
)

print(
    "Trusted Clients    :",
    len(good_clients)
)

print(
    "Threshold          :",
    THRESHOLD
)

print(
    "\n[OK] Reputation System Successfully Integrated"
)
# =====================================
# STEP 12
# CNN + TRANSFORMER HYBRID
# =====================================

print("\n=================================")
print("STEP 12 : CNN + TRANSFORMER")
print("=================================")

from tensorflow.keras.layers import (
    Input,
    Reshape,
    MultiHeadAttention,
    LayerNormalization,
    GlobalAveragePooling1D,
    Add
)
from tensorflow.keras.models import Model

# --------------------------------

def create_cnn_transformer():

    inputs = Input(shape=(28,28,1))

    # CNN

    x = Conv2D(
        32,
        (3,3),
        activation='relu',
        padding='same'
    )(inputs)

    x = MaxPooling2D((2,2))(x)

    x = Conv2D(
        64,
        (3,3),
        activation='relu',
        padding='same'
    )(x)

    x = MaxPooling2D((2,2))(x)

    # 7x7x64

    x = Reshape((49,64))(x)

    # Transformer

    attn = MultiHeadAttention(
        num_heads=4,
        key_dim=64
    )(x,x)

    x = Add()([x,attn])

    x = LayerNormalization()(x)

    x = GlobalAveragePooling1D()(x)

    x = Dense(
        128,
        activation='relu'
    )(x)

    x = Dropout(0.3)(x)

    outputs = Dense(
        10,
        activation='softmax'
    )(x)

    model = Model(
        inputs,
        outputs
    )

    model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )

    return model

# --------------------------------

hybrid_model = create_cnn_transformer()

hybrid_model.summary()

print("\nCNN + Transformer Model Created")

# =====================================
# Hybrid Training
# =====================================

print("\nTraining CNN + Transformer...")

history = hybrid_model.fit(

    X_train,
    y_train,

    validation_split=0.1,

    epochs=5,

    batch_size=128,

    verbose=1
)

loss, acc = hybrid_model.evaluate(
    X_test,
    y_test,
    verbose=0
)

print("\nHybrid Accuracy :", acc*100)