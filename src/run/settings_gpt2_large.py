# Every setting for training GPT-2 large (774M) from scratch on FineWeb-Edu, in one place.
# train_gpt2.py and compare_to_openai.py read this file when given --size large -- change values here, not in the scripts.
# (The two folders -- where the shards are, and where checkpoints go -- are command-line flags instead,
# since they differ from machine to machine.)
# The recipe: GPT-2 large's shape, trained with the GPT-3 paper's settings for its 760M model, on FineWeb-Edu like
# small and medium. Only the shape, the learning rates, the batch split (16 x 32), how much data it sees, the snapshot
# steps (more of them, for the longer run), and the OpenAI model it's compared against differ from settings_gpt2_medium.py.

# --- the model: GPT-2 large ---
context_length = 1024
embed_dim = 1280
num_layers = 36
num_heads = 20
dropout = 0.0               # one pass over fresh tokens never shows the model the same text twice, so there's
                            # little to overfit; nanoGPT and llm.c use 0.0 here (GPT-1 used 0.1; the GPT-2 and
                            # GPT-3 papers don't give a value)

# --- the batch: 524,288 tokens per step (the GPT-3 paper's, for 760M too) ---
#   tokens per step = batch_size x accumulation_steps x context_length = 16 x 32 x 1024 = 524,288
batch_size = 16             # windows per micro-batch, sized for one H100 80GB: medium used 16.4 GB at 8, large is
                            # estimated at ~53 GB at 16 (to be confirmed by a smoke test)
accumulation_steps = 32     # Out of memory? Halve batch_size and double this, to keep 524,288

# --- training ---
# There's no num_steps: the run is ONE pass over the training shards, worked out from the data. The data is prepared
# with `prepare_data.py --train-tokens 15480601600` (20 x 774,030,080 parameters, Chinchilla's ratio): all of
# FineWeb-Edu's sample-10BT, then new pages from sample-100BT -- about 29,500 steps.
# Fix the random draws: the starting weights and the sample. (On an NVIDIA GPU, two runs can still differ
# in the last decimals.)
seed = 1337
max_learning_rate = 2.5e-4  # the learning rate climbs to this over warmup_steps (GPT-3 paper, 760M: below medium's
                            # 3e-4, since bigger models need gentler steps),
warmup_steps = 715          # = GPT-3's 375M warmup tokens / 524,288 tokens per step (the same for every size)
min_learning_rate = 2.5e-5  # then eases down to this, 10% of the max, by the last step
max_gradient_norm = 1.0     # cap the total gradient size; GPT-3 paper's value
weight_decay = 0.1          # GPT-3 paper's value
momentum_decay = 0.9        # AdamW's "beta1"
bumpiness_decay = 0.95      # AdamW's "beta2": the GPT-3 paper's 0.95 (book runs use the default, 0.999)

# --- how often ---
# Each save replaces the file before it: last.pt (to resume) is ~9.3 GB, best.pt (the weights) ~3.1 GB. On Google
# Drive the replaced copies go to Drive's Trash -- up to ~730 GB over a full run, about 12 GB an hour -- so empty it
# every few hours.
eval_interval = 500         # check the validation loss every this many steps (and at the last one);
                            # best.pt is saved whenever it's the lowest so far
checkpoint_interval = 500   # save last.pt every this many steps (and at the end): a disconnect loses at most this many.
                            # Large's steps take about 7 s on an H100, so 500 is roughly an hour of a ~60 h run
print_interval = 10         # print a progress line every this many steps (and at the last one)

# --- copies of the weights along the way ---
# With save_snapshots on, the run folder's snapshots/ keeps a copy of the weights after each of snapshot_steps
# (0 = before training): 0, 50, then every 100 up to 29,500, 297 in all -- close enough together to see when the
# model picks something up. The same spacing as small and medium, so all the sizes can be compared after the same
# amount of text. ~3.1 GB each, ~920 GB in all -- unlike best.pt and last.pt, nothing replaces them as training goes
# on. The weights after the last step are in last.pt.
save_snapshots = False      # True: keep them, to look back at how the model learned (off by default, for the space)
snapshot_steps = [0, 50] + list(range(100, 29_600, 100))

# --- two speed switches: they change how fast it trains, not what it learns ---
fast_attention = True       # True: the same math, computed faster -- FlashAttention on recent NVIDIA GPUs
compile_model = True        # True: torch.compile -- faster on NVIDIA GPUs, after some compiling (~1 min for small,
                            # likely longer for large's 36 layers; a bit more at the first validation check).
                            # Must be False on a Mac GPU: PyTorch's compiler gives wrong gradients there

# --- the sample written after training ---
prompt = "In this lesson, we will learn"
max_new_tokens = 60
top_k = 50                  # pick each next token from the top_k likeliest

# --- the comparison ---
openai_model = "gpt2-large"    # OpenAI's model of this size, on Hugging Face: compare_to_openai.py scores against it
