# MemLedger: architecture and mathematics

Technical design spec for v1. It defines the operators, their cost, and exactly
what is guaranteed. Implementation lives in `src/memledger/`.

## 1. Notation

| Symbol | Meaning |
|---|---|
| $T$ | context length in tokens |
| $d$ | model width |
| $L$ | number of layers |
| $H$ | query heads |
| $H_{kv}$ | KV heads |
| $d_h$ | head dimension |
| $G = H/H_{kv}$ | query heads per KV head |
| $d_{ff}$ | MLP width |
| $B$ | KV cache budget (tokens) |
| $W$ | recency window |
| $b$ | cache bits per element (2, 4, 8, 16) |
| $d_c$ | KV latent dimension |
| $M$ | memory slots |
| $V$ | vocabulary size |

## 2. The model

Token embedding $E \in \mathbb{R}^{V \times d}$, then $L$ pre-norm blocks:

$$
x^{(0)} = E[\text{token}], \qquad
u^{(\ell)} = x^{(\ell-1)} + \mathrm{Mix}^{(\ell)}\!\left(\mathrm{RMSNorm}(x^{(\ell-1)})\right), \qquad
x^{(\ell)} = u^{(\ell)} + \mathrm{MLP}\!\left(\mathrm{RMSNorm}(u^{(\ell)})\right),
$$

$$
\mathrm{RMSNorm}(x) = \frac{x}{\sqrt{\frac{1}{d}\lVert x\rVert_2^2 + \epsilon}} \odot \gamma,
\qquad
\mathrm{MLP}(x) = W_{\text{down}}\big(\mathrm{SiLU}(W_{\text{gate}}x) \odot W_{\text{up}}x\big),
$$

and logits $= W_{\text{out}}\,\mathrm{RMSNorm}(x^{(L)})$ with $W_{\text{out}}$ tied to $E$.

$\mathrm{Mix}^{(\ell)}$ is either an attention layer (Section 3) or a gated
linear-attention layer (Section 5). Every $k$-th layer is linear:
$\mathrm{Mix}^{(\ell)}$ is GLA when $(\ell+1) \bmod k = 0$.

## 3. Attention

### 3.1 Dense causal attention

For query $q_t \in \mathbb{R}^{d_h}$, keys $k_j$, values $v_j \in \mathbb{R}^{d_h}$:

$$
a_{tj} = \frac{\exp\!\left(q_t^\top k_j / \sqrt{d_h} + m_{tj}\right)}{\sum_{j' \le t} \exp\!\left(q_t^\top k_{j'} / \sqrt{d_h} + m_{tj'}\right)},
\qquad
o_t = \sum_{j \le t} a_{tj} v_j,
$$

with $m_{tj} = 0$ for $j \le t$ and $-\infty$ otherwise.

### 3.2 Grouped-query attention (GQA)

$H_{kv}$ KV heads, each shared by $G$ query heads. K/V memory per token per
layer is $2 H_{kv} d_h \cdot b/8$ bytes. At the 50M geometry
($L=12, H_{kv}=2, d_h=64, b=16$) that is $512$ B per layer and $6{,}144$ B/token
across 12 layers.

### 3.3 Latent KV (MLA-style)

Per token $x_t$:

$$
c_t = W_D x_t \in \mathbb{R}^{d_c}, \qquad
k_t = W_{U_k} c_t, \qquad v_t = W_{U_v} c_t .
$$

The cache stores $c_t$ and the absolute position $t$ (not $K,V$). On read:

$$
\tilde{k}_t = R_t\, W_{U_k} c_t, \qquad \tilde{q}_t = R_t\, q_t,
$$

where $R_t$ is the block-diagonal RoPE rotation at position $t$:

$$
R_t = \mathrm{diag}\!\left(R(t\theta_0), \dots, R(t\theta_{d_h/2-1})\right),
\quad
R(\phi) = \begin{pmatrix}\cos\phi & -\sin\phi\\ \sin\phi & \cos\phi\end{pmatrix},
\quad
\theta_i = 10{,}000^{-2i/d_h}.
$$

Because $R_t^\top R_s = R_{s-t}$, attention depends only on the relative
position. Cache per token per layer is $d_c b/8$ bytes plus a position
($8$ B) and an eviction score ($4$ B). At $d_c=64, b=16$: $128$ B vs $512$ B for
GQA, a $4\times$ reduction before quantization.

### 3.4 External memory prefix

Memory slots $m_1,\dots,m_M \in \mathbb{R}^d$ are projected with the same
$W_K, W_V$ (or $W_D$ then $W_{U}$) and prepended to the keys/values:

$$
K' = [\,W_K m_1, \dots, W_K m_M,\; K\,], \qquad V' = [\,W_V m_1, \dots, W_V m_M,\; V\,].
$$

Memory keys are never RoPE-rotated and are visible to every query. They are
**not written to the cache**: they are recomputed from the current memory state
each forward, so the text cache is unchanged.

Memory slots carry a position signal so that the prefix is not a bag of tokens:

$$
m_i = E[\text{token}_i] + \mathrm{PE}(i), \qquad
\mathrm{PE}(i)_{2j} = \sin\!\left(i/10000^{2j/d}\right), \quad
\mathrm{PE}(i)_{2j+1} = \cos\!\left(i/10000^{2j/d}\right).
$$

### 3.5 Bounded KV cache

Define the accumulated query-key score of key $j$ after $t$ steps:

$$
s_j^{(t)} = \sum_{\tau \le t} \max_{h \le H} \left(q_{\tau,h}^\top k_{j,h}\right).
$$

When the cache exceeds $B$, keep

$$
\mathcal{C}_t = \operatorname*{arg\,topk}_{j \le t-W}\left(s_j^{(t)}\right) \;\cup\; \{t-W+1,\dots,t\},
\qquad |\mathcal{C}_t| = B,
$$

i.e. the most recent $W$ tokens plus the highest-scoring older ones. This is
the exact greedy solution of

$$
\max_{\mathcal{C} \subseteq [t],\; |\mathcal{C}| \le B,\; \{t-W+1,\dots,t\} \subseteq \mathcal{C}} \sum_{j \in \mathcal{C}} s_j^{(t)},
$$

because the objective is modular. The score is a *proxy*, not the true attention
mass: $q^\top k$ ranks keys for one query (attention is monotone in it), and the
max over heads plus accumulation is a heuristic for future queries. The
approximation error in the attention output is bounded by the evicted mass:

$$
\lVert o_t - \hat{o}_t \rVert_2 \;\le\; 2 \max_j \lVert v_j \rVert_2 \sum_{j \notin \mathcal{C}_t} a_{tj}.
$$

No bound on the evicted mass is claimed; it is measured.

## 4. Quantization

### 4.1 Symmetric quantizer

For $x \in \mathbb{R}^{n}$ and $b$ bits, $q_{\max} = 2^{b-1}-1$:

$$
s = \frac{\max_i |x_i|}{q_{\max}}, \qquad
q_i = \operatorname{clamp}\!\left(\operatorname{round}(x_i/s),\, -q_{\max}-1,\, q_{\max}\right), \qquad
\hat{x}_i = s\,q_i .
$$

Scales are per token (latent cache) or per token per KV head (GQA). Values are
stored unsigned and bit-packed along the last dimension: $8/b$ values per byte.

### 4.2 Error bound

$$
|x_i - \hat{x}_i| \le \frac{s}{2} = \frac{\max_i |x_i|}{2 q_{\max}},
$$

so the relative-to-max error is at most $1/(2q_{\max})$: $0.39\%$ at 8 bits,
$7.1\%$ at 4 bits, $50\%$ at 2 bits. This is an input-space bound; it does not
by itself bound the output error. The draft/verify construction in
`generate/speculative.py` is what restores exact outputs when required.

### 4.3 Packing

For $b < 8$, the last dimension must be divisible by $8/b$. Packing is along the
last dimension only; sequence indexing and concatenation never touch packed
bytes.

## 5. Recurrent state: gated linear attention

### 5.1 Recurrence

Per head, with state $S_t \in \mathbb{R}^{d_k \times d_v}$:

$$
S_t = a_t S_{t-1} + k_t v_t^\top, \qquad o_t = q_t^\top S_t, \qquad a_t = \sigma(w_g^\top x_t) \in (0,1).
$$

Inference memory is $d_k d_v$ per head, independent of $T$.

### 5.2 Exact chunked form

Within a chunk of length $C$, let $l_t = \sum_{u \le t} \log a_u \le 0$ and let
$S_0$ be the state at the chunk start. Unrolling:

$$
S_t = e^{l_t} S_0 + \sum_{s \le t} e^{l_t - l_s} k_s v_s^\top,
$$

$$
o_t = e^{l_t} q_t^\top S_0 + \sum_{s \le t} e^{l_t - l_s} (q_t^\top k_s)\, v_s^\top .
$$

The chunk update is

$$
S_C = e^{l_C} S_0 + \sum_{s} e^{l_C - l_s} k_s v_s^\top .
$$

Implementation: the intra-chunk term is a causal $C \times C$ attention with the
decay bias $e^{l_t - l_s}$ (stable because $l_t - l_s \le 0$ for $s \le t$); the
inter-chunk term is $e^{l_t} q_t^\top S_0$; the state update is one matmul. Cost
per chunk is $O(C^2 d + C d^2)$, so $O(T C d + T d^2)$ total and $O(d^2)$ memory.

## 6. Exact text ledger

### 6.1 Objects

A span is $(\text{id}, \text{tokens} \in \mathbb{N}^{n}, \text{text}, \text{source}, \text{identifiers})$.
The ledger keeps two indexes: raw identifier $\to$ span ids, and normalized
(whitespace-collapsed, case-folded) identifier $\to$ span ids. **It stores no KV
cache.**

### 6.2 Lookup guarantee

If identifier $i$ is in the index and the router selects it, the returned span is
the verbatim stored token sequence: storage and lookup are lossless. The
end-to-end exact-ID answer path is a *copy* from the span (or constrained
decoding over its tokens), not free-form generation. This is what makes the
100% claim a property of the system rather than a hope about the LM.

### 6.3 Size

For $n$ tokens: $4n$ B for int32 tokens, plus text bytes, plus the index. At 4M
tokens this is tens of MB. The KV for the same context is GBs.

## 7. Router

Given query features $\phi(q)$ (identifier match, retrieval scores, state verbs,
uncertainty), the router chooses a source

$$
\pi(q) \in \{\text{ledger}, \text{sketch}, \text{state}, \text{sparse KV}, \text{fallback}\}.
$$

The fallback scans the exact store when uncertainty exceeds $\tau$. Two numbers
are always reported: recall under oracle routing (storage ceiling) and recall
under learned routing (the real system). Their gap is the routing research
problem.

## 8. Consolidation-expansion mechanics

### 8.1 Order-gap

For knowledge state $\theta$, evidence $e$, consolidation $Q$, expansion $P_e$,
and metric $d$:

$$
\Omega(\theta;e) = d\!\left(Q(P_e(\theta)),\, P_e(Q(\theta))\right),
$$

with the decision-level variant
$\Omega^\pi(\theta;e) = d_{\mathcal{Z}}\!\left(\pi(Q(P_e\theta)), \pi(P_e(Q\theta))\right)$.

### 8.2 Control rules

Windowed stopping (settle when the mean gap is small):

$$
\tau_{\text{stop}} = \inf\left\{t \ge t_0 : \frac{1}{w}\sum_{s=t-w}^{t-1}\Omega(S_s;e_s) < \varepsilon\right\}.
$$

Consolidation scheduling (consolidate when accumulated gap exceeds cost $c$):

$$
\sum_{i=\tau}^{t}\Omega(S_i;e_i) > c.
$$

### 8.3 KV instantiation

$\theta$ = one layer's KV cache, $P_e$ = append evidence, $Q$ = prune to budget,
$\pi$ = attention readout for a probe query. Implemented in
`models/opmech.py`.

## 9. Memory accounting

### 9.1 Per-token formulas (one layer)

| Cache | Bytes per token |
|---|---:|
| GQA fp16 | $2 H_{kv} d_h \cdot 2$ |
| GQA $b$-bit | $2 H_{kv} d_h \cdot b/8$ + scale + score |
| MLA fp16 | $d_c \cdot 2$ + pos + score |
| MLA $b$-bit | $d_c \cdot b/8$ + scale + pos + score |
| GLA state | $H d_k d_v \cdot b_{\text{state}}$ (per layer, fixed) |

### 9.2 At 4M tokens, 50M geometry

| Configuration | Bytes/token | Total at 4M |
|---|---:|---:|
| GQA fp16 | 6,144 | 24.0 GiB |
| Latent fp16 | 1,680 | 6.6 GiB |
| Latent 4-bit | 552 | 2.2 GiB |
| Latent 2-bit | 360 | 1.4 GiB |
| Text ledger | ~4–16 | ~16–64 MB |

The first four are *caches*; the ledger is the exact store. The 68 MB headline is
a GPU working-set claim at a bounded budget, not the total.

### 9.3 Working set

With $B = 2048$ and latent 4-bit: $552 \times 2048 \approx 1.1$ MiB of KV, plus
GLA state ($192$ KiB for three layers) and the index/sketch/ledger allowance.

## 10. Training objectives

$$
\mathcal{L} = \mathcal{L}_{\text{LM}}
+ \lambda_{\text{KL}}\mathcal{L}_{\text{KL}}
+ \lambda_{\text{ret}}\mathcal{L}_{\text{ret}}
+ \lambda_{\text{route}}\mathcal{L}_{\text{route}}
+ \lambda_{\text{state}}\mathcal{L}_{\text{state}}
+ \lambda_{\text{budget}}\mathcal{R}_{\text{budget}}.
$$

- $\mathcal{L}_{\text{LM}} = -\sum_t \log p_\theta(x_t \mid x_{<t})$.
- $\mathcal{L}_{\text{KL}} = \sum_t \mathrm{KL}\!\left(p_{\text{teacher}}(\cdot \mid x_{<t}) \,\|\, p_{\text{student}}(\cdot \mid x_{<t})\right)$ on long-context batches.
- $\mathcal{L}_{\text{ret}}$: InfoNCE over query/span pairs.
- $\mathcal{L}_{\text{route}}$: cross-entropy against oracle source labels.
- $\mathcal{L}_{\text{state}}$: cross-entropy or squared error between the model's state answer and exact replay.
- $\mathcal{R}_{\text{budget}} = \left(\max(0, \text{bytes} - B_{\text{target}})\right)^2$.

## 11. Complexity

| Path | Time per layer | Memory |
|---|---|---|
| Dense attention | $O(T^2 d_h)$ | $O(T H_{kv} d_h)$ |
| Bounded attention | $O(T B d_h)$ | $O(B H_{kv} d_h)$ |
| MLA reconstruction | $+O(T B d_c)$ | $O(B d_c)$ |
| GLA | $O(T C d + T d^2)$ | $O(d^2)$ |
| Ledger lookup | $O(1)$ expected | $O(n)$ text |
| Router | $O(M d)$ | $O(M d)$ |

## 12. Guarantees and limits

**Proposition 1 (conditional exactness).** If identifier $i$ is in the ledger
index and the router returns its span, exact-ID extraction from the span yields
the stored value exactly. The guarantee is conditional on routing and on copy
extraction.

**Proposition 2 (state replay).** For any event sequence, replaying from a checkpoint gives the exact final state. The neural state is a fast approximation, not the source of truth.

**Proposition 3 (conceptual recall).** No guarantee. It is measured on held-out paraphrase queries.

**Proposition 4 (impossibility).** For arbitrary content, exact recall with bounded memory is impossible. A counting argument suffices: a memory of $m$ bits has at most $2^m$ distinguishable states; to recall $N$ independent values each drawn from $2^n$ possibilities exactly, it must distinguish $2^{nN}$ cases, so $m \ge nN$. The exact ledger evades the bound only because it is not bounded memory: it stores the information as text.

The honest summary: **exactness is a property of where the information is stored, not of how cleverly the cache is compressed.**

## 13. Architecture specification

Layer pattern for the 1.5B target (strawman, to be ablated):

- $L=24$, $d=2048$, $H=16$, $H_{kv}=4$, $d_h=128$, $d_{ff}=8192$.
- MLA latent $d_c=256$, cross-layer sharing every 2 layers.
- Gated linear attention every 4th layer (6 layers), state $d_k=d_v=64$.
- KV budget $B$, window $W$, 4-bit cache; exact ledger; memory prefix.

Parameter count:

$$
N = Vd + \sum_{\ell \in \text{attn}} \left(d^2 + d\,d_c + 2 d_c H_{kv} d_h + d^2 + 3 d d_{ff} + 2d\right)
+ \sum_{\ell \in \text{gla}} \left(4d^2 + dH + 3 d d_{ff} + 2d\right) + d .
$$

The 50M-class proxy today: $V=65{,}536$ (shared 64K byte-level BPE), $d=512$,
$L=12$, $H=8$, $H_{kv}=2$, $d_h=64$, $d_{ff}=2048$, GQA, $N=79{,}180{,}288$
(50M-class backbone plus the 33.6M-parameter tied embedding).

## 14. Open design decisions

1. MLA vs GQA at 50M: latent dimension, cross-layer sharing ratio.
2. GLA layer ratio and state rank.
3. KV budget $B$ and window $W$ per context length.
4. Quantization bits per layer (sensitivity-based allocation).
5. Router features and training signal.
6. Whether exact-ID extraction is a copy head, constrained decoding, or a tool call.
7. Memory slot cap and position encoding.
8. Whether the event log lives at the token, event, or tool-call level.

## 15. Deployment budget: 900 MB

Inference, batch 1, 4M context, latent 4-bit working set ($B=2048$), a text ledger for 4M tokens, sketch/index, and a runtime reserve. Indicative split:

| Component | Budget |
|---|---:|
| KV working set (bounded) | 1–68 MB |
| Ledger + identifier index | ~40 MB |
| Sketch + block index | ~20 MB |
| Runtime / activations / scratch | ~50 MB |
| **Weights** | **the remainder** |

What fits:

| Model | Weight format | Weights | Total (approx.) |
|---|---|---:|---:|
| 50M | fp16 | 100 MB | ~210 MB |
| 350M | fp16 | 700 MB | ~810 MB |
| 400M | fp16 | 800 MB | ~910 MB (at the limit) |
| 700M | 4-bit | 350 MB | ~460 MB |
| 1.5B | 4-bit | 750 MB | ~920 MB (over unless the working set shrinks) |

What does not fit: 1.5B fp16 (3 GB), 8-bit 1.5B (1.5 GB), and any 27B model (13.5 GB even at 4-bit).

Consequences:

- The 27B/100M reference setting is out of scope for this deployment.
- The paper's scale-up target should be **~350M at fp16** (comfortable margin) or **1.5B at 4-bit** (tight, requires quantized deployment weights and a small working set).
- The 50M research model already fits with a large margin, which is why we can afford the memory-hierarchy experiments.
- Training memory is separate and much larger: weights + gradients + optimizer state (AdamW is ~16 bytes/parameter in mixed precision) + activations. The 900 MB limit is an inference budget.
