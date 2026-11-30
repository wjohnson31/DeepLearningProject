# Routing / Load Balancing Within a Small Mixture-of-Experts Transformer

*CS 4644/7643 Project Proposal*

**William Johnson, Karan Jaitly**

## 1. Project Summary

Mixture-of-experts Transformers allow for model capacity to increase through the replacement of the feed forward network with multiple networks and specifically activating only a few with each individual token. However, there is the issue of repeatedly selecting the same experts which can leave others trained less accurately. Also, sparce models tend to be slower than dense models on one GPU. This is due to routing introducing overhead. We want to discuss and investigate when small MoE model can offer quality that is better than a dense Transformer at a similar cost of computations along with the trade offs of routing and load balancing affects.

We define our main project to be autoregressive language modeling on TinyStories. The model will, first, take a sequence of text tokens and make a probability distribution prediction for the next specific token at every position. We will train small models and compare the top-k routing along with the expert counts and then we will test a gradually reduced load balancing coefficient. We define our hypothesesis to be that stronger balancing early on in training will be able to give experts the the ability to learn wheras weaker baalncing later allows for very useful specialization. This is a great study for our small team of two people and we will work on implementation, comparisons, and analysis.

## 2. Related Work

Vaswani et al. Vaswani et al. (2017) first introduced the Transformer that had attention and feed-forward blocks in order to provide the backbone for dense baseline. Now, Shazeer et al. Shazeer et al. (2017) showed sparse expert layers with motivating conditional computation along with managing unequal experts and how to navigate that. Then, switch transformers (Fedus et al. Fedus et al. (2022)) was able to simplify routing to just one expert for each token using a auxiliary balancing objective. For our project, we will use a Switch-inspired top-1 model that has a fixed coefficient as our main MoE baseline. This will go alongside a dense transformer.

Now, expert choice routing (Zhou et al. Zhou et al. (2022)) allows experts to select tokens with a budget. This makes a new approach to load allocation and it informs our analysis. However, developing this routing system is not within the scope of our study. ST-MoE (Zoph et al. Zoph et al. (2022)) researched sparse-model stability and introduced a router z-loss. This will be used across our MoE experiments. TinyStories (Eldan & Li Eldan & Li (2023)) gives a very simple language-modeling setting that is capable of situating small models. Our specific study veers from large-scale MoE experiments by focusing on a compact, one-GPU autoregressive model. We will isolate a balancing schedule across fixed-coefficient controls.

## 3. Proposed Method

Our proposed solution will implement a four block, pre-normalized decoder using PyTorch with a width of 192 and a context length of 128. WE will also have four attention heads and feed-forward hidden width of 768. Within the version of MoE the 2 and 4th blocks replace the feed forward networks with $E$ independent experts. After, the linear router selects the top-$k$ experts for every token, the original router will weight the outputs with softmax. Inputs have a shape of $B \times 128$ and outputs $B \times 128 \times V$ with $V = 4096$. We can ultimately expect around 2.5-7 million parameters across our planned models. This is below our 20 million limit. For MoE models, the next token cross entropy plus routing regularizers will be minimized using loss:

$$
\mathcal{L} = \mathcal{L}_{\mathrm{CE}} + \alpha(s)\mathcal{L}_{\mathrm{bal}} + 10^{-3}\mathcal{L}_z
$$

$$
\mathcal{L}_{\mathrm{bal}} = E \sum_{j=1}^{E} f_j P_j
$$

Here $f_j$ is the fraction of hard top-k assignments being sent to the specific expert $j$. Z-loss is the mean squared log-sum-exp of the logits of the router and both losses are averaged across the layers.

The table below shows us the configurations and the dense counterparts with width $kh$ at blocks that correspond specifically to the MoE layers and $h$ elsewhere. This is shown to match active feed forward computation and then we also have attention and routing in forward-FLOP estimates. So, also, every run will share the same optimizer settings along with the data order and 20 million training token exposures across each. Also, a Fixed-.01 MoE and dense-k1 along with scheduled MoE will use three seeds while other configurations are exploratory. This will be for a total of 14 runs. We want to show that the held out token weighted perplexity along with validation loss versus tokens and estimated FLOPs, training tokens per second and finally the peak GPU memory. So, we will output these results in testing. The perplexity will also disclude the various routing penalties and only the top 2 outputs will have the dense compute control compared with it.

**Table 1: Experimental configurations for dense and MoE models.**

| Configuration | Experts | Top-k | Balancing Coefficient |
| --- | ---: | ---: | ---: |
| Dense-k1 / Dense-k2 | - | - | - |
| Reference MoE | 4 | 1 | 0.01 |
| Expert-count ablation | 8 | 1 | 0.01 |
| Top-k ablation | 4 | 2 | 0.01 |
| Balancing controls (2) | 4 | 1 | 0 / 0.001 |
| Proposed schedule | 4 | 1 | $0.01 \to 0.001$ |

## 4. Datasets / Environments

The dataset we will use is the original public dataset called TinyStories which we will get access to through Hugging Face. This dataset contains short, relatively simple stories, making it a reasonable setting for our process of studying a small language model with limited compute. The language is simple than most other approaches, but still remains non trivial and requires the model to learn meaningful patterns allowing it to be beneficial for our use case. We will create a reproducible subset containing approximately 10 million subword tokens from this subset all while retaining the whole stories. We will not be splitting them in partitions. We will make sure to remove any overlaps between training and held out data in ways such as text deduplication. We will, first, divide the official validation stories into separate development and final test sets. This will target around 200,000 tokens for each. Then, we will fix a 4096 token byte level BPE tokenizer on only training text. We will then freeze it, thus, preserving story boundaries with end of story tokens.

The training subset we are using provides us with around 78,000 128 length blocks. This can support batched training and repeated experiments. We will first start with AdamW, a learning rate warmup. Next, we will pivot to cosine decay, gradient clipping, and finally mixed precision. For our environment, we want to train on a single T4-class GPU, due to that being what we can easily have access to through google colab. This should be enough for our dataset. Next, we will do a short pilot experiment in order to properly establish throughput, memory se, and training token budget before we get to the main experiments. Then, we can make sure adjust for any computation limitations that we will come across before we get too deep. We are planning on using development loss for both checkpoint selection and configuration. We have made sure to ensure tokenization and evaluation windows remains exactly identical across the various models. This makes perplexity comparatable.

## 5. Potential Risks

There are a few potential risks of our project. First, sparse routing could introduce enough overhead that practical training time exceeds the theoretical arithmetic cost. Our initial pilot will help account for this by giving us estimates for total training time, with our target being around 40 GPU hours. If our projected costs get too high, we can try measures like reducing the common training budget or model width, ensuring that any changes are consistent through the different dense and MoE models.

Other risks include expert collapse, unstable gradients, and overfitting the training subset. We will retain a common z loss across our MoE experiments and investigate failures through planned balancing controls. Higher load entropy alone doesn’t show better language modeling though. If the schedule doesn’t outperform fixed network balancing, or MoE doesn’t outperform dense models, we can simply report results and analyze the results behind it. It is important that we don’t force misleading favorable results if MoE models truly don’t give better performance at our compute scale, and just accept any potential risks and talk about potential reasons for the lack of improvements.

## 6. Conclusion

Overall, the work needed to be done includes data preparation, the dense backbone, compute measurement, expert routing, balancing losses, and utilization instrumentation. We are planning on dividing work by full tasks, to reduce things like complexity of merge requests, risks of overlapping work, and flexibility of each person’s schedule. However, we will make sure to thoroughly review and understand each person’s work when picking up on it to complete your own task, for 2 main reasons. First, this will help ensure that previous work was done correctly and to the scope and intention of the project, and eliminate any accumulation of technical debt. Second, this is important for our individual learnings, since we believe this project should also be a learning experience and so each group member should have a good understanding of the overall design and implementation instead of just their fragmented pieces. Overall, we will divide tasks so each member still has substantial modeling and experimental work while still maintaining one shared training pipeline.

We want to make sure we finish preprocessing, dense and MoE baselines, preliminary comparisons, and routing visualizations before our November deadline. Then, we will mainly focus on the balancing timetable along with the repeated seed tests after November and on. The documents such as replicable configurations, MoE against dense model curves, and the utilization charts will be among our final deliverables for this project. We are excited to get started!

## References

- Ronen Eldan and Yuanzhi Li. Tinystories: How small can language models be and still speak coherent english? arXiv preprint arXiv:2305.07759, 2023. URL <https://arxiv.org/abs/2305.07759>.

- William Fedus, Barret Zoph, and Noam Shazeer. Switch transformers: Scaling to trillion parameter models with simple and efficient sparsity. Journal of Machine Learning Research, 23(120):1-39, 2022. URL <https://jmlr.org/papers/v23/21-0998.html>.

- Noam Shazeer, Azalia Mirhoseini, Krzysztof Maziarz, Andy Davis, Quoc Le, Geoffrey Hinton, and Jeff Dean. Outrageously large neural networks: The sparsely-gated mixture-of-experts layer. In International Conference on Learning Representations, 2017. URL <https://arxiv.org/abs/1701.06538>.

- Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N. Gomez, Lukasz Kaiser, and Illia Polosukhin. Attention is all you need. In Advances in Neural Information Processing Systems, volume 30, 2017. URL <https://arxiv.org/abs/1706.03762>.

- Yanqi Zhou, Tao Lei, Hanxiao Liu, Nan Du, Yanping Huang, Vincent Zhao, Andrew Dai, Zhifeng Chen, Quoc Le, and James Laudon. Mixture-of-experts with expert choice routing. In Advances in Neural Information Processing Systems, volume 35, 2022. URL <https://arxiv.org/abs/2202.09368>.

- Barret Zoph, Irwan Bello, Sameer Kumar, Nan Du, Yanping Huang, Jeff Dean, Noam Shazeer, and William Fedus. St-moe: Designing stable and transferable sparse expert models. arXiv preprint arXiv:2202.08906, 2022. URL <https://arxiv.org/abs/2202.08906>.
