"""Write the experiment queues. Every ablation changes one factor of the ResNet18 reference (BASE)."""
from pathlib import Path

BASE = ("--model resnet18.a1_in1k --image-size 256 --epochs 12 --batch-size 32 --lr 2e-4 --head-lr-mult 10 "
        "--weight-decay 0.05 --ema 0.995 --label-smoothing 0.1 --class-weight-power 0.5")
NOAUG = "--rotate 0 --scale 0 --translate 0 --hflip 0 --brightness 0 --contrast 0 --gamma 0"
RECIPE = "--epochs 12 --batch-size 32 --lr 2e-4 --head-lr-mult 10 --weight-decay 0.05 --ema 0.995 --label-smoothing 0.1 --class-weight-power 0.5"
VIT = ("--image-size 518 --epochs 12 --batch-size 32 --micro-batch 4 --eval-batch-size 32 --lr 1e-4 --layer-decay 0.75 "
       "--weight-decay 0.05 --drop-path 0.1 --dropout 0 --ema 0.995 --label-smoothing 0.1 --class-weight-power 0.5")
BIG = "--image-size 512 --epochs 15 --batch-size 32 --micro-batch 8 --eval-batch-size 32 --weight-decay 0.05 --drop-path 0.2 --ema 0.995 --label-smoothing 0.1 --class-weight-power 0.5"

EXPERIMENTS = {
    "vit-raddino-518": "--model raddino " + VIT,
    "vit-dinov2-518": "--model dinov2 " + VIT,
    "cnn-cnxs-512": f"--model convnext_small.in12k_ft_in1k_384 --lr 1e-4 --head-lr-mult 10 {BIG}",
    "cnn-effv2s-512": f"--model tf_efficientnetv2_s.in21k_ft_in1k --lr 2e-4 --head-lr-mult 10 {BIG}",
    "vit-raddino-518-s7": f"--model raddino {VIT} --seed 7",
    "vit-raddino-518-nolld": f"--model raddino {VIT} --layer-decay 0 --head-lr-mult 1",
    "cnn-r50-384": f"--model resnet50.a1_in1k --image-size 384 --micro-batch 16 {RECIPE}",
    "cnn-dn121-384": f"--model densenet121.tv_in1k --image-size 384 --micro-batch 16 {RECIPE}",
    "abl-e24": f"{BASE} --epochs 24",
    "abl-lr5e-4": f"{BASE} --lr 5e-4",
    "abl-lr1e-4": f"{BASE} --lr 1e-4",
    "abl-e6": f"{BASE} --epochs 6",
    "vit-raddino-224": f"--model raddino {VIT} --image-size 224 --micro-batch 32",
    "abl-he-res512": f"{BASE} --equalize he --image-size 512",
    "abl-cw1": f"{BASE} --class-weight-power 1",
    "abl-base-s3": f"{BASE} --seed 3",
    "abl-base-s2": f"{BASE} --seed 2",
    "abl-base-s1": f"{BASE} --seed 1",
    "abl-base-s2026": f"{BASE} --seed 2026",
    "abl-pad": f"{BASE} --resize pad",
    "abl-ls": f"{BASE} --class-weight-power 0",
    "abl-wce": f"{BASE} --label-smoothing 0",
    "abl-strongaug": f"{BASE} --rotate 15 --scale 0.15 --translate 0.1 --brightness 0.2 --contrast 0.25 --gamma 0.25 --erase 0.25",
    "abl-scratch": f"{BASE} --no-pretrained",
    "abl-res512": f"{BASE} --image-size 512",
    "abl-res384": f"{BASE} --image-size 384",
    "abl-res224": f"{BASE} --image-size 224",
    "abl-noflip": f"{BASE} --hflip 0",
    "abl-base-s7": f"{BASE} --seed 7",
    "abl-focal": f"{BASE} --focal-gamma 2 --label-smoothing 0",
    "abl-sampler": f"{BASE} --class-weight-power 0 --sampler-power 0.5",
    "abl-he": f"{BASE} --equalize he",
    "abl-clahe": f"{BASE} --equalize clahe",
    "abl-crop": f"{BASE} --resize crop",
    "abl-noaug": f"{BASE} {NOAUG}",
    "abl-ce": f"{BASE} --label-smoothing 0 --class-weight-power 0",
    "abl-base": BASE,
}
# The workstation runs this list with two lanes: lane A from the top (ViTs first), lane B from the
# bottom (the ResNet18 reference and its ablations first); they meet in the middle. EfficientNetV2-S, the
# second ViT seed and the no-layer-decay ViT sit in the middle, so they run last (optional extras).
# Mac fallback list (used only while the shared GPU was occupied; cancelled once it became free).
MAC = ["abl-base", "abl-ce", "abl-noaug", "abl-crop", "abl-clahe", "abl-he", "abl-sampler", "abl-focal",
       "abl-noflip", "abl-res224", "abl-scratch", "abl-strongaug", "abl-base-s7"]

here = Path(__file__).parent
(here / "experiments_gpu.tsv").write_text("".join(f"{k}\t{v}\n" for k, v in EXPERIMENTS.items()))
(here / "experiments_mac.tsv").write_text("".join(f"{k}\t{EXPERIMENTS[k]}\n" for k in MAC))
print(len(EXPERIMENTS), "GPU experiments;", len(MAC), "Mac fallback experiments")
