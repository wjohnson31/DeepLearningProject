# Routing / Load Balancing Within a Small Mixture-of-Experts Transformer

*CS 4644/7643 Project Milestone*

**William Johnson, Karan Jaitly**

## 1. Introduction

Mixture-of-experts Transformers allow for model capacity to increase through the replacement of the feed forward network with multiple networks and specifically activating only a few with each individual token. However, there is the issue of repeatedly selecting the same experts which can leave others trained less accurately. Also, sparce models tend to be slower than dense models on one GPU. This is due to routing introducing overhead. We want to discuss and investigate when small MoE model can offer quality that is better than a dense Transformer at a similar cost of computations along with the trade offs of routing and load balancing affects.

We define our main project to be autoregressive language modeling on TinyStories. The model will, first, take a sequence of text tokens and make a probability distribution prediction for the next specific token at every position.

We have now been able to implement and train a dense Transformer baseline marked as D1 along with a top-1 MoE model marked as M1. We kept everything the same including the tokenizer, data, and configuration for training. The experiments that we continue will compare different coefficients for load balancing along with a decreasing balancing schedule and finally, different types of configurations for routing.

Our hypothesis that remains is that early load balancing that is good in training allows for consistent training to be applied to the experts. Weaker balancing later, however, can raise strengths in specializations and so we will continue to test this with a decreasing balancing coefficient and compare those results to the results of using a fixed coefficient.

## 2. Related Work

Vaswani et al. Vaswani et al. (2017) first introduced the Transformer that had attention and feed-forward blocks in order to provide the backbone for dense baseline. Now, Shazeer et al. Shazeer et al. (2017) showed sparse expert layers with motivating conditional computation along with managing unequal experts and how to navigate that. Then, switch transformers (Fedus et al. Fedus et al. (2022)) was able to simplify routing to just one expert for each token using a auxiliary balancing objective. For our project, we will use a Switch-inspired top-1 model that has a fixed coefficient as our main MoE baseline. This will go alongside a dense transformer.

Now, expert choice routing (Zhou et al. Zhou et al. (2022)) allows experts to select tokens with a budget. This makes a new approach to load allocation and it informs our analysis. However, developing this routing system is not within the scope of our study. ST-MoE (Zoph et al. Zoph et al. (2022)) researched sparse-model stability and introduced a router z-loss. This will be used across our MoE experiments. TinyStories (Eldan & Li Eldan & Li (2023)) gives a very simple language-modeling setting that is capable of situating small models. Our specific study veers from large-scale MoE experiments by focusing on a compact, one-GPU autoregressive model. We will isolate a balancing schedule across fixed-coefficient controls.

## 3. Problem Decomposition & Detailed Technical Approach

### 3.1 Task And Data Preparation

Our primary task for testing our model is autoregressive next token prediction on the original TinyStories release. We kept the original training and validation text files, normalized whitespace, and preserved case. We removed duplicate stories, and instead used deterministic whole story prefixes for selection. We retained 45,852 stories (∼10M tokens) for training, 1,047 stories (200,000 tokens) for development, and 1042 stories (∼200,000 tokens) for the final test. The final test partition has been prepared but we haven’t fully evaluated on it yet.

We trained a tokenizer on the kept training stories, which was then frozen, giving an overall vocabulary size of 4096. The stories with each split were joined separately using EOS tokens as dividers. These windows can cross between stories, meaning we also don’t reset attention at the EOS boundaries. We also made sure to use the same cached data, tokenizer, and sampling setup for both dense and MoE models.

### 3.2 Dense Backbone And Expert Routing

We will use D1 to describe our dense baseline model. It has four pre-normalized causal decoder blocks, model width 192, four attention heads, head dimension 48, and context 128. Each dense FFN is $192 \to 768 \to 192$ with GELU between the linear layers. WE have learned token and position embeddings, a final LayerNorm, and tied token embedding/output weights. We also use a 0.1 dropout on embedding, attention, and residual output paths. For initialization, our linear and embedding weights have std 0.02, our linear biases start at zero, and all model weights are trained from scratch. The input shape is $B \times 128$ and the output logits have shape $B \times 128 \times 4096$, where $B$ is the size of the microbatch.

Comparing our M1 model to D1, we kept the same exact decoder setup but replaced the Feed Forward Networks in the second and fourth block with new blocks that contained a router and four independent experts, with each expert using the same $192 \to 768 \to 192$ structure. For each token we compared the router logits and applied softmax over the experts. We then selected the exper with the highest probability. Finally, we evaluated each expert’s assigned Feed Forward Networks before finally putting the outputs back to their original positions.

$$
p_n = \operatorname{softmax}(r_n), \qquad
e_n = \arg\max_i p_{ni}, \qquad
o_n = p_{n,e_n} F_{e_n}(h_n).
\tag{1}
$$

### 3.3 Loss, Training, And Evaluation

We define cross entropy as mean next token negative log likelihood. For one MoE layer and microbatch, there are $N$ valid tokens, $E = 4$ experts, $r$ router logits, and $p$ softmax probability. Let $f_i$ be the fraction of hard top 1 assignments sent to expert $i$, and $P_i$ be its mean softmax probability. Losses are calculated per microbatch and averaged across the two accumulation steps. D1 doesn’t use any auxiliary penalties but M1 uses fixed alpha = 0.01.

$$
f_i = \frac{1}{N}\sum_{n=1}^{N}\mathbf{1}[e_n = i], \qquad
P_i = \frac{1}{N}\sum_{n=1}^{N} p_{ni}.
\tag{2}
$$

$$
\mathcal{L}_{\mathrm{bal}} = E\sum_{i=1}^{E} f_i P_i, \qquad
\mathcal{L}_z = \frac{1}{N}\sum_{n=1}^{N}\left(\log\sum_{i=1}^{E} e^{r_{ni}}\right)^2.
\tag{3}
$$

$$
\mathcal{L}_{\mathrm{train}} = \mathcal{L}_{\mathrm{CE}} + \alpha(u)\overline{\mathcal{L}}_{\mathrm{bal}} + 0.001\overline{\mathcal{L}}_z.
\tag{4}
$$

The bars indicate that each auxiliary loss is averaged across the two MoE layers.

We define M6 as being the same MoE architecture except with a changing balancing coefficient. $u$ is the zero based optimizer update index, with a linear decline from 0.01 to 0.001 during the first half, and then a constant value of 0.001 after reaching the minimum at index 2,500. We use this approach because stronger initial balancing gives experts an opportunity to learn, while weaker pressure later on could allow useful workload differences. We have not yet checked the performance of M6 though.

$$
\alpha(u) = 0.01 - 0.009\min\left(\frac{2u}{5000}, 1\right).
\tag{5}
$$

Both D1 and M1 use seed 0 and are trained using a Tesla T4 GPU. Autocast and gradient scaling use FP16, while router calculations and losses use FP32. Each completed 5000 optimizer updates and 20.5M target token exposures. Our AdamW optimizer used betas (0.9, 0.95), epsilon 108, and weight decay 0.1. Our learning rate had a linear warmup to 0.001, followed by cosine decay toward 0.0001. The microbatch size was 16 with two accumulation steps, giving an effective batch size of32. The learning rate warmup lasted 200 updates, and gradient clipping used a global norm value of 1.

We selected the checkpoint with the lowest development CE among trained evaluations. During evaluation, we disabled dropout and kept routing penalties out of CE and perplexity. We defined the analytical cost as estimated forward matmul FLOPs/token. Its current scope excludes backward computation, dispatch and indexing, and smaller operations. We separately measured other metrics like throughput and allocated CUDA memory. We averaged token negative log likelihood over all 200,064 development targets and calculated perplexity as exp(CE).

### 3.4 Research Hypotheses

**H1: conditional capacity.** Our first hypothesis is that a mixture of experts model that uses four expert top 1 architecture with a fixed alpha value of 0.01 will have a lower CE/perplexity than a dense model. We controlled for equal token exposures, data, context, and optimizer. Our reasoning behind this hypothesis is that extra conditional Feed Forward capacity could improve prediction in cases of similar active computations. Our current evidence uses one seed, but we will need to assess repeated seeds to further verify.

**H2: balancing and expert use.** Our second hypothesis is that our M1 model with alpha 0.01 will have higher normalized assignment entropy and lower held out cross entropy versus M4 which uses alpha 0, keeping the four expert architecture, exposure, z-loss, and other training settings fixed. Our reason for this is that balancing may counter repeated preference for a few experts and the resulting unequal training. M4 has not been trained yet so we will need to test this hypothesis throughout the rest of the project.

**H3: changing balancing pressure.** Our third hypothesis is that the M6 model will have lower final cross entropy than the M1 and M5 models, which each use fixed alpha values of 0.01 and 0.001, once again holding architecture, data, exposures, z-loss, and training settings fixed. Our reasoning behind this is that initially stronger balancing followed by looser pressure could be more beneficial than keeping a fixed coefficient throughout.

## 4. Experiments And Results

### 4.1 Dense Versus Reference MoE

To reiterate, D1 is our dense baseline for next token prediction, while M1 is our completed fixed balancing sparse reference for the proposed scheduled method. Table 4.1 shows the matched comparison.

| Metric | D1: dense | M1: top-1 MoE |
| --- | ---: | ---: |
| Development CE (nats/token) | 2.441404 | 2.382156 |
| Development perplexity | 11.489166 | 10.828220 |
| Stored trainable parameters | 2,590,848 | 4,367,624 |
| Est. forward matmul FLOPs/token | 5,505,024 | 5,508,096 |
| Profiled target tokens/second | 164,111.56 | 83,507.26 |
| Cumulative training-update time (s) | 124.69 | 246.71 |
| Peak allocated CUDA memory (MiB) | 237.85 | 278.42 |

M1 CE is lower by 0.0592, and perplexity is lower by 5.75 percent relative to D1. Cumulative training update time for M1 is about double D1’s, while throughput is about half. To synthesize, M1 has better prediction quality in this run, but it comes with a substantial measured execution costs. Possible explanations include dispatch and smaller expert batches but we will have to investigate further to know for sure. The estimated forward matmul FLOPs per token differed by only 0.0558 percent, although M1 stored 68.58 percent more parameters.

### 4.2 Routing Behavior

At the 5000th update, the assignments from M1’s experts were fairly even in both of the MoE blocks. We calculated normalized entropy as $-\sum_{i=1}^{4} f_i\log(f_i)/\log(4)$. Values near 1 mean more balanced aggregate usage, but we can’t conclude yet that the experts learned different semantic roles, and until M4 is trained, we can’t conclude that balancing loss caused this.

| MoE block | Expert 1 | Expert 2 | Expert 3 | Expert 4 | Normalized entropy |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2 | 26.71% | 22.09% | 24.87% | 26.32% | 0.9981 |
| 4 | 22.95% | 28.39% | 26.67% | 21.99% | 0.9960 |

## 5. Next Steps

The rest of our work includes finishing our balancing controls (completing M4, M5, and M6) and repeating runs for our existing models, which is important because it will rule out whether ot not any quality gains were just because of variance. We also need to complete our architecture analysis and cost analysis and investigate any practical risks. This includes examining routing overhead and running additional expert count (four vs. eight) and top k ablations. If compute becomes limited with our current resources using google colab, we will prioritize any balancing controls needed for our main conclusions of our project. Potential setbacks include instability and/or neglected experts, and if we run into this we will look at factors like cross entropy, routing losses, and layer by layer usage, and then if necessary, change our setup accordingly.

Getting ready for the final deliverable, we want to try and resolve any incomplete runs and have our final decisions set by the end of November at the latest. After we have finalized our architecture and any other decisions, we will complete our evaluation and final report during that first week of December leading up to the due date and presentation. Our final evidence will include our quality cost comparisons and utilization plots. Our success criteria for our project is a tested comparison of balancing versus no balancing and scheduling of high and low coefficient constants. We will make sure to be upfront about any unsupported hypotheses and limitations: our goal for this project is to learn about transformers archiecture through analysis, not to force a breakthrough result if the evidence is anticlimactic.

## References

- Ronen Eldan and Yuanzhi Li. Tinystories: How small can language models be and still speak coherent english? arXiv preprint arXiv:2305.07759, 2023. URL <https://arxiv.org/abs/2305.07759>.

- William Fedus, Barret Zoph, and Noam Shazeer. Switch transformers: Scaling to trillion parameter models with simple and efficient sparsity. Journal of Machine Learning Research, 23(120):1-39, 2022. URL <https://jmlr.org/papers/v23/21-0998.html>.

- Noam Shazeer, Azalia Mirhoseini, Krzysztof Maziarz, Andy Davis, Quoc Le, Geoffrey Hinton, and Jeff Dean. Outrageously large neural networks: The sparsely-gated mixture-of-experts layer. In International Conference on Learning Representations, 2017. URL <https://arxiv.org/abs/1701.06538>.

- Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N. Gomez, Lukasz Kaiser, and Illia Polosukhin. Attention is all you need. In Advances in Neural Information Processing Systems, volume 30, 2017. URL <https://arxiv.org/abs/1706.03762>.

- Yanqi Zhou, Tao Lei, Hanxiao Liu, Nan Du, Yanping Huang, Vincent Zhao, Andrew Dai, Zhifeng Chen, Quoc Le, and James Laudon. Mixture-of-experts with expert choice routing. In Advances in Neural Information Processing Systems, volume 35, 2022. URL <https://arxiv.org/abs/2202.09368>.

- Barret Zoph, Irwan Bello, Sameer Kumar, Nan Du, Yanping Huang, Jeff Dean, Noam Shazeer, and William Fedus. St-moe: Designing stable and transferable sparse expert models. arXiv preprint arXiv:2202.08906, 2022. URL <https://arxiv.org/abs/2202.08906>.
