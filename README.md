# TinyImagesUltra
Ultra-Scale Pretraining on Tiny-Ass Images

## General Structure & Progress
To begin with we only implement a completely vanilla transformer, tasked with generating images from byte sequences alone. This may seem like nonsense at first---at least when comparing to modern, patch-embedding based image transformers---this repo is mostly an academic exercise in how to implement and utilize frontier techniques. Because the results of this will never be deployed anywhere we can thus choose a task that is simple to understand and extendable to any image dataset of choice. We base the first vanilla implementation on the dense transformer presented in (Generating Long Sequences with Sparse Transformers)[https://arxiv.org/abs/1904.10509] and for downstream "frontier" approaches we will use the color tokenization scheme first introduced in (Generative Pretraining from Pixels)[https://proceedings.mlr.press/v119/chen20s/chen20s.pdf] which, as outlined in Section 3.2 (Context Reduction), reduces the input sequence length for every image by clustering (R, G, B) values to a dictionary representation by k-means with k=512. To further "push the boundaries" of this transformer we will then employ a modern model architecture that includes the additions and considerations outlined below. This will allow us integration with TorchTitan, and play with the full Ultra-Scale toybox, ranging from 4/5D Parallelism to hardware-specific low-precision training. The rough outline of the project looks as such:  

### Datasets  
* CIFAR-10: 		32x32x3 	3072 Sequence length  
* ImageNet64: 	64x64x3		12288 Sequence length (4096 after context reduction)  
* ImageNet256:	256x256x3	196608 Sequence length (65536 after context reduction)

Where needed, or sensible, we will pretrain only on smaller subsets of the full training data to avoid burning thousands of dollars on GPU rentals for intermediate results.  
We offer both channel-first and pixel-first serialization, we will discuss potential drawbacks of either of these methods later. 
For the baseline models we use fixed height-width-channel position embeddings, and will consider learned embeddings vs RoPE (and others) in later sections. 
Class conditioning can be implemented by adding a prefix token, this will be implemented for all models where, if no labels are available in the training data, or none is given during inference, we will just pass -1 to the model instead.

### Free Lunch on Modern Hardware
Our dense vanilla attention baseline will quickly run out of memory (as can be observed by inspecting GPU memory flame-graphs for deep models like the 128 layer 2 head transformer trained in the sparse attention paper). This is where we will introduce FlashAttention to drastically cut down on memory and improve speed "for free". Device specific kernels will be left for discussion in later chapters, when we will be taking a look at low-precision training beyond BF16. 
Here we will also take a cursory look at activation checkpointing/recomputation and offloading techniques to squeeze out as much throughput as possible from single GPU setups.
This section will, like outlined earlier, introduce BF16 training, as FP16 had also been utilized by Child et al. In their paper on Sparse Attention.  
Our main motivations will be both optimizing throughput to reduce idle time and thus, hopefully, keep cost as low as possible, and also increasing effective batch size as much as possible which will allow us to get away with larger learning rates without negatively influencing convergence behavior. As a last "Freebie" we will also talk about the advantages of Kernel Fusion & torch.compile for additional low-effort high-reward performance improvements.

### Flash Attention & Mixed Precision Training
The default settings yield vanilla attention, which is of course not ideal and are just kept here for benchmarking & comparison to flash attention. This also means that we are training in FP32 unless specified via `--bf16`. 
`--attention` can be set to either `spda`, using PyTorch's builtin automatic SDPA dispatch, whereas `flash` uses the FlashAttention backend for causal prefill/training and requires a device supporting `--bf16`. Cached rectangular attention uses automatic dispatch for inference. 
BF16 is left as is, using FP32 parameters and optimizer states.
```bash
python src/train.py --batch-size 16 --benchmark --attention manual
python src/train.py --batch-size 16 --benchmark --attention sdpa --bf16
python src/train.py --batch-size 32 --benchmark --attention flash --bf16
python src/train.py --batch-size 16 --epochs 100 --attention flash --bf16
```

Benchmark mode uses CIFAR-10 training batches and exits without saving checkpoints or evaluating. It includes data loading, transfer, forward, backward, gradient clipping and optimizer updates. Defaults: 20 warmup steps and 100 timed steps. These can be adjusted with `--benchmark-warmup` and `--benchmark-steps`.  
CUDA is synchronized at timing boundaries. Target tokens/s counts batch_size * (sequence_length - 1) per step. Peak allocated and reserved CUDA memory are PyTorch allocator statistics recorded after the end of warmup. TODO: export flame graphs for visualization. Reserved memory might include cached allocations from warmup. 
TODO: profiling kernel timelines, use a separate profiler run (later chapter better suited).  

### Benchmark Results

| Attention | Precision | Steps/s | Mean Step (ms) | Target Tokens/s | Peak Allocated (GiB) | Peak Reserved (GiB) | Runtime (s) |
|-----------|-----------|--------:|---------------:|----------------:|---------------------:|--------------------:|------------:|
| Manual    | FP32      | 1.078   | 927.36         | 52,985          | 44.674               | 45.582              | 92.736      |
| SDPA      | BF16      | 15.232  | 65.65          | 748,460         | 2.890                | 3.170               | 6.565       |
| Flash     | BF16      | 15.328  | 65.24          | 753,174         | 2.890                | 3.170               | 6.524       |

**Benchmark configuration:** Batch size 16, 100 measured steps, 20 warmup steps.

This concludes chapter 1.

### General Pretraining Techniques
This section will dissect what is happening during training i.e. the optimization of model parameters. Here we will dive into Learning Rate Scheduling, Gradient Clipping, Gradient Accumulation, weight decay & regularization, optimizing Learning Rate by considering batch sizes, numerical stability and initialization schemes, and a discussion on optimizers (AdamW vs Muon). We will discuss distributed implementation of these optimizers, as well as optimizers for extremely large batch training in later sections.

### Architectural Tweaks
As outlined in the introduction we will update our transformer architecture to match modern LLMs. This will allow us to more efficiently use the available hardware and integrate nicely with TorchTitan. We will consider, among others, the following:  
Pre-norm vs post-norm (standard), RMSNorm vs LayerNorm, SwiGLU vs conventional MLPs (short discussion on distributed implementations here suitable), RoPE vs Learned absolute positions, QK normalization, Residual Scaling, Weight Init, Attention logit stability.  
### Modern Attention Variants
To get us to the frontier we will also consider various alternatives to vanilla attention. We are not at this stage yet, so here is a rough outline of what might be useful to try:  
Multi-Head Attention (Baseline), Multi-Query Attn, Grouped-Query Attn, Gated Attn, Sliding-Window Attn, Multi-Head Latent Attn, Sparse Attn, etc.
(Hint here at how one might implement attention in a distributed way, splitting along either dimension, or directly going with Ring-Attention like communication schemes. Nice segue to multi-node parallelism either way).  

### Distributed Training Primer (TODO)
	Data Parallelism -> Entire model + optimizer state must fit on one GPU
	FSDP -> Sharding of Parameters, Gradients, Optimizer States
		Introduction of All-Gather, Reduce-Scatter, Compute+Communication overlap
		Sharding Granularity, FSDP2 + Per-Parameter sharding, Hybrid Sharded data parallelism
	Tensor Paralllelism -> Split Matrix operations across GPUs
		Row-parallel vs column-parallel linear layers
		Attention head partitioning
		MLP partitioning
		Sequence Parallelism
		Async Tensor parallelism
	Pipeline Parallelism -> Split Model vertically across devices
		GPipe, 1F1B, Interleaved 1F1B, Zero-bubble schedules, Microbatch scheduling
	Context Parallelism -> Distribute sequence dimension
		Sequence partitioning
		KV communication
		Ring Attention
		Ulysses-style all-to-all
		Causal load imbalance
		Communication overhead vs attention computation
	Expert Parallelism
		All-to-all communication is key
		Sparse model capacity
	How does TorchTitan allow users to compose these strategies without their heads exploding?
	Hardware topology becomes direct part of discussion.
	DeviceMesh & DTensor from the ground up.



### Expert Parallelism (TODO)
5. Mixture of Experts
	Total params vs Active params
	Top-k routing
	Router logits and softmax
	Expert capacity
	Load balancing
		Auxiliary balancing losses
		Auiliary-loss-free balancing
	Expert collapse
	Token dropping vs dropless routing
	Shared experts
	All-to-all communication
	Grouped GEMMs
	Fused dispatch and combine operations
	-> At this point architecture and systems engineering become inseparable

TODO
7. Infrastructural Considerations
	Distributed Checkpointing
	Asynchronous checkpoint writing
	Optimizer-state restoration
	RNG-state restoration
	Data-loader state restoration
	Resuming training with different parallel configurations (!)
	Checkpoint storage bandwidth

TODO
8. Data Pipelines
	Data loading & preprocessing
	Prefetching
	Pinned Memory
	Host-to-device transfers
	Distributed sampling
	Deterministic shuffling
	Dataset sharding
	Data-loader bottlenecks
	Reproducibility & Recovery after crashes or device outages.
	
TODO
9. Performance Measurements
	Tokens/s throughput
	Images/s throughput
	MFU Model FLOPs utilization
	peak memory Hardware utilization & feasibility
	Step time: End-to-end performance
	Validation loss of course
	GPU-hours & total cost
	Scaling efficiency -> How effective is Multi-GPU at all?
	Communication time: Distributed overhead
	Time to target loss: Actual training efficiency.

Structure: 
	Vanilla transfomer + CIFAR-10 byte modeling
	Flash Attention BF16 + torch.compile
	Full Modern Training recipe
	Imagenet 64 -> introducing longer sequences
		Activation checkpointing, FSDP, TP + CP
	Pipeline Parallelism -> Model Depth
	MoE and EP -> Sparse capacity
	Multi-node training -> Network Topology
	Ablations
		Low-precision training like NVFP4 etc.

Torch Titan: 
	Model Definitions
	Parallelism
	DeviceMesh & DTensor
	Training Recipes
	Model Conversion
	Checkpointing 
	Metrics
	


## Loading Images as Sequences of Bytes

```python
from torch.utils.data import DataLoader
from byte_images import ByteImageDataset, plot_samples

# `order` specifies if data is loaded pixel by pixel or channel by channel
ds = ByteImageDataset('./data', dataset='cifar10', split='train',
                      download=True, order='pixel')

loader = DataLoader(ds, batch_size=16, shuffle=True, num_workers=0)

tokens, labels = next(iter(loader))  # [B, H*W*3], [B]; torch.long

fig, axes = plot_samples(tokens, height=32, width=32, order=ds.order,
                         labels=labels, class_names=ds.classes, ncols=4)

import matplotlib.pyplot as plt
plt.show()
```

Folder labels are sorted immediate subdirectory names, with nested images
inheriting that class; root-level images get -1. Folder mode does not infer
train/val splits: pass the desired split directory. ImageNet batch labels are
kept as stored (official files are 1-based); CIFAR labels are 0-based. Normalize
labels explicitly before training a class-conditioned model.

`encode_image` accepts PIL or HWC uint8 RGB arrays. `decode_image` returns an
HWC uint8 NumPy array. Pixel order is RGBRGB...; channel order is R...G...B....
Only byte values 0..255 are emitted; add BOS/EOS or other special tokens in a
separate training wrapper. Plotting expects raw byte tokens, not special tokens.
`plot_samples` accepts one sequence or a [B,L] batch and returns a figure and
2D axes array; pass `save_path` to save a figure, and close it after logging.  
