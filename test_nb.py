import os, math, warnings
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers, models, optimizers
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import train_test_split
warnings.filterwarnings('ignore')
tf.get_logger().setLevel('ERROR')

CONFIG = {
    'num_clients': 3, 'batch_size': 256, 'val_split': 0.10, 'random_seed': 42, 'non_iid_alpha': 0.3,
    'rounds': 5, 'local_epochs': 3, 'lr': 0.001
}
np.random.seed(CONFIG['random_seed'])
tf.random.set_seed(CONFIG['random_seed'])
data = np.load('data/processed_data.npz')
X_scaled, y_sm = data['X_scaled'], data['y_sm']
NUM_CLASSES = len(np.unique(y_sm))
y_ohe = to_categorical(y_sm, num_classes=NUM_CLASSES)

X_train_global, X_val, y_train_global, y_val = train_test_split(
    X_scaled, y_ohe, test_size=CONFIG['val_split'], random_state=CONFIG['random_seed'], stratify=y_sm
)
INPUT_DIM = X_train_global.shape[1]
print(f'Train: {X_train_global.shape[0]} | Validation: {X_val.shape[0]}')
def plot_metrics(name, rounds_list, t_acc, v_acc, t_loss, v_loss):
    fig, axes = plt.subplots(1, 2, figsize=(14, 4))
    axes[0].plot(rounds_list, t_acc, 'o-', label='Train Acc', color='#4CAF50')
    axes[0].plot(rounds_list, v_acc, 's-', label='Val Acc', color='#2196F3')
    axes[0].set_title(f'{name} - Accuracy', fontweight='bold')
    axes[0].set_xlabel('Round')
    axes[0].set_ylabel('Accuracy')
    axes[0].grid(True, alpha=0.3); axes[0].legend()
    
    axes[1].plot(rounds_list, t_loss, 'o-', label='Train Loss', color='#FF9800')
    axes[1].plot(rounds_list, v_loss, 's-', label='Val Loss', color='#F44336')
    axes[1].set_title(f'{name} - Loss', fontweight='bold')
    axes[1].set_xlabel('Round')
    axes[1].set_ylabel('Loss')
    axes[1].grid(True, alpha=0.3); axes[1].legend()
    
    os.makedirs('results', exist_ok=True)
    plt.tight_layout()
    plt.savefig(f'results/{name.replace(" ", "_")}_metrics.png')
    plt.show()
def make_iid_partitions(X, y, n_clients, seed=42):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(X))
    size = len(X) // n_clients
    return [(X[idx[i*size:(i+1)*size]], y[idx[i*size:(i+1)*size]]) for i in range(n_clients)]

def make_non_iid_partitions(X, y, n_clients, alpha=0.3, seed=42):
    rng = np.random.default_rng(seed)
    y_labels = np.argmax(y, axis=1)
    c_idx = [[] for _ in range(n_clients)]
    for cls in range(NUM_CLASSES):
        cls_idx = np.where(y_labels == cls)[0]
        rng.shuffle(cls_idx)
        props = rng.dirichlet([alpha] * n_clients)
        counts = (props * len(cls_idx)).astype(int)
        counts[-1] = len(cls_idx) - counts[:-1].sum()
        start = 0
        for i, cnt in enumerate(counts):
            c_idx[i].extend(cls_idx[start:start+max(0,cnt)].tolist())
            start += max(0,cnt)
    return [(X[np.array(idx)], y[np.array(idx)]) for idx in c_idx]

iid_parts = make_iid_partitions(X_train_global, y_train_global, CONFIG['num_clients'])
niid_parts = make_non_iid_partitions(X_train_global, y_train_global, CONFIG['num_clients'], alpha=CONFIG['non_iid_alpha'])
print('Partitions generated.')
def create_client_model():
    m = models.Sequential([
        layers.Input(shape=(INPUT_DIM,)),
        layers.Dense(128, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.2),
        layers.Dense(64, activation='relu'),
        layers.Dense(NUM_CLASSES, activation='softmax')
    ])
    return m
# 1. FedAvg
def run_fedavg(parts, label):
    gw = create_client_model().get_weights()
    rh, ta, va, tl, vl = [], [], [], [], []
    for r in range(1, CONFIG['rounds']+1):
        res, t_accs, t_losses = [], [], []
        for Xk, yk in parts:
            m = create_client_model()
            m.compile(optimizer=optimizers.Adam(CONFIG['lr']), loss='categorical_crossentropy', metrics=['accuracy'])
            m.set_weights(gw)
            h = m.fit(Xk, yk, epochs=CONFIG['local_epochs'], batch_size=CONFIG['batch_size'], verbose=0)
            res.append((len(Xk), m.get_weights()))
            t_accs.append(h.history['accuracy'][-1]); t_losses.append(h.history['loss'][-1])
        
        N = sum(n for n, _ in res)
        gw = [sum(n * w[j] for n, w in res) / N for j in range(len(gw))]
        
        m_eval = create_client_model()
        m_eval.compile(loss='categorical_crossentropy', metrics=['accuracy'])
        m_eval.set_weights(gw)
        v_loss, v_acc = m_eval.evaluate(X_val, y_val, verbose=0)
        
        rh.append(r); ta.append(np.mean(t_accs)); va.append(v_acc); tl.append(np.mean(t_losses)); vl.append(v_loss)
        print(f'{label} Round {r} | Val Acc: {v_acc:.4f}')
    plot_metrics(label, rh, ta, va, tl, vl)

print('--- IID FEDAVG ---')
run_fedavg(iid_parts, 'FedAvg IID')
print('--- NON-IID FEDAVG ---')
run_fedavg(niid_parts, 'FedAvg Non-IID')
# 2. FedSGD (1 Epoch, Full Batch Proxy)
def run_fedsgd(parts, label):
    gw = create_client_model().get_weights()
    rh, ta, va, tl, vl = [], [], [], [], []
    for r in range(1, CONFIG['rounds']+1):
        res, t_accs, t_losses = [], [], []
        for Xk, yk in parts:
            m = create_client_model()
            m.compile(optimizer=optimizers.SGD(CONFIG['lr']), loss='categorical_crossentropy', metrics=['accuracy'])
            m.set_weights(gw)
            h = m.fit(Xk, yk, epochs=1, batch_size=max(128, len(Xk)//10), verbose=0)
            res.append((len(Xk), m.get_weights()))
            t_accs.append(h.history['accuracy'][-1]); t_losses.append(h.history['loss'][-1])
            
        N = sum(n for n, _ in res)
        gw = [sum(n * w[j] for n, w in res) / N for j in range(len(gw))]
        
        m_eval = create_client_model()
        m_eval.compile(loss='categorical_crossentropy', metrics=['accuracy'])
        m_eval.set_weights(gw)
        v_loss, v_acc = m_eval.evaluate(X_val, y_val, verbose=0)
        
        rh.append(r); ta.append(np.mean(t_accs)); va.append(v_acc); tl.append(np.mean(t_losses)); vl.append(v_loss)
        print(f'{label} Round {r} | Val Acc: {v_acc:.4f}')
    plot_metrics(label, rh, ta, va, tl, vl)

print('--- IID FEDSGD ---')
run_fedsgd(iid_parts, 'FedSGD IID')
print('--- NON-IID FEDSGD ---')
run_fedsgd(niid_parts, 'FedSGD Non-IID')
# 3. FedProx
def run_fedprox(parts, label, mu=0.1):
    gw = create_client_model().get_weights()
    rh, ta, va, tl, vl = [], [], [], [], []
    for r in range(1, CONFIG['rounds']+1):
        res, t_accs, t_losses = [], [], []
        gw_t = [tf.constant(w) for w in gw]
        
        for Xk, yk in parts:
            m = create_client_model()
            m.set_weights(gw)
            opt = optimizers.Adam(CONFIG['lr'])
            ds = tf.data.Dataset.from_tensor_slices((Xk, yk)).batch(CONFIG['batch_size'])
            
            epoch_loss, epoch_acc = [], []
            for _ in range(CONFIG['local_epochs']):
                run_loss, run_acc = [], []
                for xb, yb in ds:
                    with tf.GradientTape() as tape:
                        pred = m(xb, training=True)
                        ce = tf.reduce_mean(tf.keras.losses.categorical_crossentropy(yb, pred))
                        prox = sum([tf.reduce_sum(tf.square(w - gt)) for w, gt in zip(m.trainable_variables, gw_t)])
                        loss = ce + (mu / 2.0) * prox
                    grads = tape.gradient(loss, m.trainable_variables)
                    opt.apply_gradients(zip(grads, m.trainable_variables))
                    cat_acc = tf.reduce_mean(tf.cast(tf.equal(tf.argmax(pred,1), tf.argmax(yb,1)), tf.float32))
                    run_loss.append(loss.numpy()); run_acc.append(cat_acc.numpy())
                epoch_loss.append(np.mean(run_loss)); epoch_acc.append(np.mean(run_acc))
            
            res.append((len(Xk), m.get_weights()))
            t_accs.append(np.mean(epoch_acc)); t_losses.append(np.mean(epoch_loss))
            
        N = sum(n for n, _ in res)
        gw = [sum(n * w[j] for n, w in res) / N for j in range(len(gw))]
        
        m_eval = create_client_model()
        m_eval.compile(loss='categorical_crossentropy', metrics=['accuracy'])
        m_eval.set_weights(gw)
        v_loss, v_acc = m_eval.evaluate(X_val, y_val, verbose=0)
        
        rh.append(r); ta.append(np.mean(t_accs)); va.append(v_acc); tl.append(np.mean(t_losses)); vl.append(v_loss)
        print(f'{label} Round {r} | Val Acc: {v_acc:.4f}')
    plot_metrics(label, rh, ta, va, tl, vl)

run_fedprox(iid_parts, 'FedProx IID')
run_fedprox(niid_parts, 'FedProx Non-IID')
# 4. FedNova
def run_fednova(parts, label):
    gw = create_client_model().get_weights()
    rh, ta, va, tl, vl = [], [], [], [], []
    for r in range(1, CONFIG['rounds']+1):
        deltas, tau_ks, ns, t_accs, t_losses = [], [], [], [], []
        for Xk, yk in parts:
            m = create_client_model()
            m.compile(optimizer=optimizers.SGD(CONFIG['lr']), loss='categorical_crossentropy', metrics=['accuracy'])
            m.set_weights(gw)
            h = m.fit(Xk, yk, epochs=CONFIG['local_epochs'], batch_size=CONFIG['batch_size'], verbose=0)
            
            wa = m.get_weights()
            tau_k = math.ceil(len(Xk) / CONFIG['batch_size']) * CONFIG['local_epochs']
            deltas.append([a - b for a, b in zip(wa, gw)])
            tau_ks.append(tau_k)
            ns.append(len(Xk))
            t_accs.append(h.history['accuracy'][-1]); t_losses.append(h.history['loss'][-1])
            
        N = sum(ns)
        tau_eff = sum(t * n for t, n in zip(tau_ks, ns)) / N
        agg = [np.zeros_like(w) for w in gw]
        
        for k in range(len(parts)):
            wk = ns[k] / N
            for j in range(len(gw)):
                agg[j] += wk * deltas[k][j] / tau_ks[k]
                
        gw = [gw[j] + tau_eff * agg[j] for j in range(len(gw))]
        
        m_eval = create_client_model()
        m_eval.compile(loss='categorical_crossentropy', metrics=['accuracy'])
        m_eval.set_weights(gw)
        v_loss, v_acc = m_eval.evaluate(X_val, y_val, verbose=0)
        
        rh.append(r); ta.append(np.mean(t_accs)); va.append(v_acc); tl.append(np.mean(t_losses)); vl.append(v_loss)
        print(f'{label} Round {r} | Val Acc: {v_acc:.4f}')
    plot_metrics(label, rh, ta, va, tl, vl)

run_fednova(iid_parts, 'FedNova IID')
run_fednova(niid_parts, 'FedNova Non-IID')
# 5. FedOpt (FedAdam)
def run_fedopt(parts, label):
    gw = create_client_model().get_weights()
    m_opt = [np.zeros_like(w) for w in gw]
    v_opt = [np.ones_like(w) * (1e-3)**2 for w in gw]
    
    rh, ta, va, tl, vl = [], [], [], [], []
    for r in range(1, CONFIG['rounds']+1):
        res, t_accs, t_losses = [], [], []
        for Xk, yk in parts:
            m = create_client_model()
            m.compile(optimizer=optimizers.Adam(CONFIG['lr']), loss='categorical_crossentropy', metrics=['accuracy'])
            m.set_weights(gw)
            h = m.fit(Xk, yk, epochs=CONFIG['local_epochs'], batch_size=CONFIG['batch_size'], verbose=0)
            res.append((len(Xk), m.get_weights()))
            t_accs.append(h.history['accuracy'][-1]); t_losses.append(h.history['loss'][-1])
            
        N = sum(n for n, _ in res)
        agg_w = [sum(n * w[j] for n, w in res) / N for j in range(len(gw))]
        
        # Server-side Adam
        for j in range(len(gw)):
            delta = agg_w[j] - gw[j]
            m_opt[j] = 0.9 * m_opt[j] + 0.1 * delta
            v_opt[j] = 0.99 * v_opt[j] + 0.01 * (delta ** 2)
            gw[j] = gw[j] + 0.01 * (m_opt[j] / (np.sqrt(v_opt[j]) + 1e-3))
            
        m_eval = create_client_model()
        m_eval.compile(loss='categorical_crossentropy', metrics=['accuracy'])
        m_eval.set_weights(gw)
        v_loss, v_acc = m_eval.evaluate(X_val, y_val, verbose=0)
        
        rh.append(r); ta.append(np.mean(t_accs)); va.append(v_acc); tl.append(np.mean(t_losses)); vl.append(v_loss)
        print(f'{label} Round {r} | Val Acc: {v_acc:.4f}')
    plot_metrics(label, rh, ta, va, tl, vl)

run_fedopt(iid_parts, 'FedOpt IID')
run_fedopt(niid_parts, 'FedOpt Non-IID')
# 6. SCAFFOLD
def run_scaffold(parts, label):
    gw = create_client_model().get_weights()
    c_global = [np.zeros_like(w) for w in gw]
    c_locals = [[np.zeros_like(w) for w in gw] for _ in parts]
    
    rh, ta, va, tl, vl = [], [], [], [], []
    for r in range(1, CONFIG['rounds']+1):
        t_accs, t_losses, dws, dcs, ns = [], [], [], [], []
        
        for k, (Xk, yk) in enumerate(parts):
            m = create_client_model()
            m.set_weights(gw)
            opt = tf.keras.optimizers.SGD(learning_rate=CONFIG['lr'])
            ck = c_locals[k]
            
            ck_t = [tf.constant(v, dtype=tf.float32) for v in ck]
            cg_t = [tf.constant(v, dtype=tf.float32) for v in c_global]
            
            ds = tf.data.Dataset.from_tensor_slices((Xk, yk)).batch(CONFIG['batch_size'])
            steps = 0
            epoch_loss, epoch_acc = [], []
            for _ in range(CONFIG['local_epochs']):
                r_loss, r_acc = [], []
                for xb, yb in ds:
                    with tf.GradientTape() as tape:
                        pred = m(xb, training=True)
                        loss = tf.reduce_mean(tf.keras.losses.categorical_crossentropy(yb, pred))
                        
                    grads = tape.gradient(loss, m.trainable_variables)
                    # Scaffold Correction
                    corr_grads = [g - c_k_val + c_g_val for g, c_k_val, c_g_val in zip(grads, ck_t, cg_t)]
                    opt.apply_gradients(zip(corr_grads, m.trainable_variables))
                    steps += 1
                    cat_acc = tf.reduce_mean(tf.cast(tf.equal(tf.argmax(pred,1), tf.argmax(yb,1)), tf.float32))
                    r_loss.append(loss.numpy()); r_acc.append(cat_acc.numpy())
                epoch_loss.append(np.mean(r_loss)); epoch_acc.append(np.mean(r_acc))
                
            wa = m.get_weights()
            delta_w = [a - b for a, b in zip(wa, gw)]
            
            c_k_new = [c + (cg - c) - dw / (steps * CONFIG['lr']) for c, cg, dw in zip(ck, c_global, delta_w)]
            dcs.append([cn - co for cn, co in zip(c_k_new, ck)])
            c_locals[k] = c_k_new
            dws.append(delta_w)
            ns.append(len(Xk))
            t_accs.append(np.mean(epoch_acc)); t_losses.append(np.mean(epoch_loss))
            
        N = sum(ns)
        gw = [gw[j] + sum(ns[k]/N * dws[k][j] for k in range(len(parts))) for j in range(len(gw))]
        c_global = [c_global[j] + sum(dcs[k][j] for k in range(len(parts))) / len(parts) for j in range(len(c_global))]
        
        m_eval = create_client_model()
        m_eval.compile(loss='categorical_crossentropy', metrics=['accuracy'])
        m_eval.set_weights(gw)
        v_loss, v_acc = m_eval.evaluate(X_val, y_val, verbose=0)
        
        rh.append(r); ta.append(np.mean(t_accs)); va.append(v_acc); tl.append(np.mean(t_losses)); vl.append(v_loss)
        print(f'{label} Round {r} | Val Acc: {v_acc:.4f}')
    plot_metrics(label, rh, ta, va, tl, vl)

run_scaffold(iid_parts, 'SCAFFOLD IID')
run_scaffold(niid_parts, 'SCAFFOLD Non-IID')
# 7. FedKT (Federated Knowledge Transfer)
# Clients implement Distillation from the Global Model soft labels.
def run_fedkt(parts, label, alpha=0.5, temperature=2.0):
    gw = create_client_model().get_weights()
    rh, ta, va, tl, vl = [], [], [], [], []
    kl_loss_fn = tf.keras.losses.KLDivergence()
    
    for r in range(1, CONFIG['rounds']+1):
        res, t_accs, t_losses = [], [], []
        
        # Build global model state for distillation targets
        g_model = create_client_model()
        g_model.set_weights(gw)
        
        for Xk, yk in parts:
            m = create_client_model()
            m.set_weights(gw)
            opt = tf.keras.optimizers.Adam(CONFIG['lr'])
            ds = tf.data.Dataset.from_tensor_slices((Xk, yk)).batch(CONFIG['batch_size'])
            
            epoch_loss, epoch_acc = [], []
            for _ in range(CONFIG['local_epochs']):
                r_loss, r_acc = [], []
                for xb, yb in ds:
                    soft_targets = g_model(xb, training=False)
                    with tf.GradientTape() as tape:
                        preds = m(xb, training=True)
                        ce_loss = tf.reduce_mean(tf.keras.losses.categorical_crossentropy(yb, preds))
                        kd_loss = kl_loss_fn(soft_targets ** (1/temperature), preds ** (1/temperature))
                        total_loss = (1 - alpha) * ce_loss + alpha * kd_loss
                    
                    grads = tape.gradient(total_loss, m.trainable_variables)
                    opt.apply_gradients(zip(grads, m.trainable_variables))
                    cat_acc = tf.reduce_mean(tf.cast(tf.equal(tf.argmax(preds,1), tf.argmax(yb,1)), tf.float32))
                    r_loss.append(total_loss.numpy()); r_acc.append(cat_acc.numpy())
                epoch_loss.append(np.mean(r_loss)); epoch_acc.append(np.mean(r_acc))
            res.append((len(Xk), m.get_weights()))
            t_accs.append(np.mean(epoch_acc)); t_losses.append(np.mean(epoch_loss))
            
        N = sum(n for n, _ in res)
        gw = [sum(n * w[j] for n, w in res) / N for j in range(len(gw))]
        
        m_eval = create_client_model()
        m_eval.compile(loss='categorical_crossentropy', metrics=['accuracy'])
        m_eval.set_weights(gw)
        v_loss, v_acc = m_eval.evaluate(X_val, y_val, verbose=0)
        
        rh.append(r); ta.append(np.mean(t_accs)); va.append(v_acc); tl.append(np.mean(t_losses)); vl.append(v_loss)
        print(f'{label} Round {r} | Val Acc: {v_acc:.4f}')
    plot_metrics(label, rh, ta, va, tl, vl)

run_fedkt(iid_parts, 'FedKT IID')
run_fedkt(niid_parts, 'FedKT Non-IID')