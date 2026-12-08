"""实验 2 · 基于 TextCNN 的文本情感分类 —— 核心代码

学号：25124294    姓名：吴欣阳
课程：2026 数据挖掘与知识处理

本脚本完成实验 2 的受控对照实验：
    1. 复用实验 1 的 Amazon 评论、分词规则与词表（window=5 的 Word2Vec 词向量）；
    2. 使用同一个 TextCNN，只改变 Embedding 的初始化方式：
           模型 A（随机初始化）：词义完全从分类任务里学；
           模型 B（实验 1 词向量）：加载 Word2Vec 矩阵，PAD 行全零，
                                     UNK 行与 A 共享同一随机初值；
    3. 两组共享数据划分、训练顺序、随机种子、轮数、优化器与测试集，
       各自按开发集 Macro-F1 选出最佳轮次，再在测试集上统一评估；
    4. 输出 Accuracy / Macro-F1 / 混淆矩阵、双轨收敛曲线、误判与分歧样本，
       并支持用同一条新评论现场对比两个模型的输出。

受控变量（两组完全一致，唯一变量是 Embedding 初始化）：
    max_len=100   batch=64   kernels=(3,4,5)   filters=100/核
    dropout=0.5   Adam(lr=1e-3)   epochs        seed=42
    同一 train / dev / test，测试集与训练集严格隔离

张量维度（Batch=B，序列长=100，词向量=128）：
    索引 [B,100]
      → Embedding + unsqueeze(1)        [B,1,100,128]   “单通道文本图像”
      → Conv2d(1,100,(k,128)) + ReLU    [B,100,98/97/96] （k=3/4/5）
      → 屏蔽补齐位置后 1-Max Pooling     [B,100] × 3
      → 拼接                            [B,300]
      → Dropout(0.5) + Linear(300,2)    [B,2]

运行方式（下列命令各为一行，路径按自己的实际目录替换）：
    # 正式实验：用实验 1 window=5 的交接目录（词表 + 词向量 + run_manifest.json）
    python main.py train --train-csv data/train_sample.csv --dev-csv data/split_check/dev.csv --test-csv data/split_check/test.csv --handoff outputs/formal/window_5 --output-dir outputs/exp02

    # 现场预测：同一条新评论，两个模型各给一次输出
    python main.py predict --output-dir outputs/exp02 "The screen is very clear, but the battery life is terrible."

    # 没有数据时：用内置合成评论 + 共现 SVD 先验跑通全流程（只用于检查代码）
    python main.py train --demo --output-dir outputs/demo

依赖：Python 3.10+，torch，numpy，matplotlib
数据：Amazon 训练集与实验 1 的 window_5 目录不随作业提交；没有数据时用 --demo。
说明：CPU 即可运行；脚本固定 torch 线程数为 2，方便在相同环境下复现。
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
import os
import random
import re
import shutil
import tempfile
import time
import unicodedata
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

# ---------------------------------------------------------------------------
# 实验约定：两组之间必须完全一致；唯一变化的是 Embedding 初始化
# ---------------------------------------------------------------------------
MAX_LENGTH = 100
BATCH_SIZE = 64
KERNELS = (3, 4, 5)
FILTERS = 100
DROPOUT = 0.5
LEARNING_RATE = 1e-3
SEED = 42
EPOCHS = 5
PAD_ID = 0
LABELS = ("negative", "positive")

# 与实验 1 的 lab_common.PREPROCESSING 完全一致；实验 2 直接复用同一套分词
PREPROCESSING = {
    "version": 1,
    "language": "English",
    "unicode": "NFKC",
    "lowercase": True,
    "html_unescape": True,
    "remove_html_tags": True,
    "token_pattern": r"[a-z]+(?:'[a-z]+)?|[0-9]+",
    "remove_stopwords": False,
    "combine": "title + space + text",
}


class Recorder:
    """同时打印到屏幕并收集日志，最后写成 training.log。"""

    def __init__(self) -> None:
        self.lines: list[str] = []

    def __call__(self, message: str = "") -> None:
        print(message, flush=True)
        self.lines.append(message)

    def save(self, path: Path) -> None:
        path.write_text("\n".join(self.lines) + "\n", encoding="utf-8")


LOG = Recorder()


# ---------------------------------------------------------------------------
# 一、数据读取与预处理（与实验 1 同一约定）
# ---------------------------------------------------------------------------
def tokenize(text: str) -> list[str]:
    """NFKC 归一化 → 去 HTML 标签 → 小写 → 正则分词，保留否定词与英文缩写。"""
    text = unicodedata.normalize("NFKC", html.unescape(text)).replace("’", "'")
    text = re.sub(r"<[^>]*>", " ", text).lower()
    return re.findall(PREPROCESSING["token_pattern"], text)


@dataclass(frozen=True)
class Review:
    """一条评论；label 沿用 Amazon 原始编码：1=负面，2=正面。"""

    label: int
    title: str
    text: str

    def tokens(self) -> list[str]:
        return tokenize(self.title + " " + self.text)

    def key(self) -> bytes:
        """只看模型可见的文本，用于判断开发/测试集是否重复。"""
        return hashlib.sha256(" ".join(self.tokens()).encode("utf-8")).digest()


def read_reviews(path: Path) -> list[Review]:
    """读取 Amazon 三列 CSV：label,title,text（首行可以是表头）。"""
    reviews: list[Review] = []
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        first = True
        for row in reader:
            if not row or not any(cell.strip() for cell in row):
                continue
            fields = [cell.strip().lower() for cell in row]
            if first and fields in (["label", "title", "text"],
                                    ["polarity", "title", "text"],
                                    ["label", "title", "content"]):
                first = False
                continue
            first = False
            if len(row) != 3 or row[0].strip() not in {"1", "2"}:
                raise ValueError(f"{path}：第 {reader.line_num} 行格式错误，应为 label(1/2),title,text")
            review = Review(int(row[0]), row[1].strip(), row[2].strip())
            if not review.tokens():
                raise ValueError(f"{path}：第 {reader.line_num} 行没有有效英文单词")
            reviews.append(review)
    if not reviews:
        raise ValueError(f"{path}：没有读到任何评论")
    return reviews


def require_training_file(path: Path) -> None:
    """防止误把开发/测试文件当训练集。"""
    if Path(path).stem.lower() in {"dev", "test", "valid", "validation"}:
        raise ValueError("训练集不能使用 dev/test 文件；请提供训练 CSV。")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_table(path: Path, fields: list[str], rows: list[dict]) -> None:
    with Path(path).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


# ---------------------------------------------------------------------------
# 二、加载实验 1 的交接文件（词表 + 词向量矩阵）
# ---------------------------------------------------------------------------
def load_handoff(folder: Path, train_file: Path) -> tuple[dict, torch.Tensor]:
    """读取 window_5 目录，并核对它确实来自这份训练集。"""
    folder = Path(folder)
    vocab = json.loads((folder / "vocab.json").read_text(encoding="utf-8"))
    preprocessing = json.loads((folder / "preprocessing.json").read_text(encoding="utf-8"))
    manifest_path = folder.parent / "run_manifest.json"
    if not manifest_path.exists():
        raise ValueError(f"缺少 {manifest_path}，无法核验词向量的数据来源。")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if preprocessing != PREPROCESSING:
        raise ValueError("分词约定与实验 1 不一致，词表不能直接复用。")
    if manifest.get("training_sha256") != sha256(train_file):
        raise ValueError("词向量不是用这份训练 CSV 训练出来的（SHA256 不一致）。")

    tokens = vocab["id_to_token"]
    ids = vocab["token_to_id"]
    if (vocab["pad_id"], vocab["unk_id"]) != (PAD_ID, 1):
        raise ValueError("词表的 PAD/UNK 编号不是约定的 0/1。")
    if ids != {token: index for index, token in enumerate(tokens)}:
        raise ValueError("vocab.json 的双向映射不一致。")

    matrix = np.load(folder / "embedding.npy", allow_pickle=False)
    if matrix.shape != (len(tokens), vocab["vector_size"]):
        raise ValueError("embedding.npy 的形状与词表长度/维度不一致。")
    if not np.isfinite(matrix).all():
        raise ValueError("词向量矩阵含有 NaN/Inf。")
    if matrix[PAD_ID].any():
        raise ValueError("PAD 行必须全零。")
    return vocab, torch.tensor(matrix, dtype=torch.float32)


# ---------------------------------------------------------------------------
# 三、模型：TextCNN（max_len=100，卷积核 3/4/5，每核 100 个滤波器）
# ---------------------------------------------------------------------------
class TextCNN(nn.Module):
    def __init__(self, vocab_size: int, embedding_size: int) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_size, padding_idx=PAD_ID)
        self.convolutions = nn.ModuleList(
            nn.Conv2d(1, FILTERS, (width, embedding_size)) for width in KERNELS
        )
        self.classifier = nn.Sequential(nn.Dropout(DROPOUT), nn.Linear(FILTERS * len(KERNELS), 2))

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        lengths = token_ids.ne(PAD_ID).sum(dim=1)          # [B]
        embedded = self.embedding(token_ids).unsqueeze(1)  # [B,1,100,128]
        features = []
        for width, convolution in zip(KERNELS, self.convolutions):
            activated = convolution(embedded).squeeze(-1).relu()   # [B,100,L_out]
            # 池化前屏蔽越过有效词长的窗口；短句至少保留一个补齐后的窗口
            valid_starts = (lengths - width + 1).clamp_min(1)
            valid = torch.arange(activated.size(-1)) < valid_starts[:, None]
            pooled = activated.masked_fill(~valid[:, None, :], 0).amax(dim=-1)  # [B,100]
            features.append(pooled)
        return self.classifier(torch.cat(features, dim=1))     # [B,300] → [B,2]


def encode(tokens: list[str], vocab: dict) -> list[int]:
    """截断到 100 个词位，不足补 PAD；词表外的词映射到 UNK。"""
    ids = [vocab["token_to_id"].get(token, vocab["unk_id"]) for token in tokens[:MAX_LENGTH]]
    return ids + [vocab["pad_id"]] * (MAX_LENGTH - len(ids))


def build_dataset(rows: list[Review], vocab: dict) -> TensorDataset:
    inputs = torch.tensor([encode(row.tokens(), vocab) for row in rows], dtype=torch.long)
    labels = torch.tensor([row.label - 1 for row in rows], dtype=torch.long)  # 1/2 → 0/1
    return TensorDataset(inputs, labels)


# ---------------------------------------------------------------------------
# 四、评价指标：Accuracy、Macro-F1、混淆矩阵（行=真实，列=预测，负/正）
# ---------------------------------------------------------------------------
def classification_metrics(target: torch.Tensor, prediction: torch.Tensor) -> dict:
    matrix = torch.bincount(target * 2 + prediction, minlength=4).reshape(2, 2)
    true_positive = matrix.diag().to(torch.float64)
    support = matrix.sum(dim=1).to(torch.float64)      # 每类真实数量
    predicted = matrix.sum(dim=0).to(torch.float64)    # 每类预测数量
    precision = true_positive / predicted.clamp_min(1.0)
    recall = true_positive / support.clamp_min(1.0)
    f1 = 2 * precision * recall / (precision + recall).clamp_min(1e-12)
    return {
        "accuracy": float(true_positive.sum() / matrix.sum()),
        "macro_f1": float(f1.mean()),
        "confusion_matrix": matrix.tolist(),
        "per_class": {
            LABELS[index]: {
                "precision": float(precision[index]),
                "recall": float(recall[index]),
                "f1": float(f1[index]),
            }
            for index in range(2)
        },
    }


@torch.inference_mode()
def evaluate(model: nn.Module, loader: DataLoader, loss_fn) -> tuple[dict, list[int]]:
    model.eval()
    total_loss = 0.0
    predictions, targets = [], []
    for inputs, labels in loader:
        logits = model(inputs)
        total_loss += loss_fn(logits, labels).item() * labels.size(0)
        predictions.append(logits.argmax(dim=1))
        targets.append(labels)
    target = torch.cat(targets)
    prediction = torch.cat(predictions)
    return {**classification_metrics(target, prediction), "loss": total_loss / len(target)}, prediction.tolist()


# ---------------------------------------------------------------------------
# 五、训练一个分支（A 或 B），返回模型、测试指标、预测与逐轮记录
# ---------------------------------------------------------------------------
def train_arm(name: str, splits, initial: torch.Tensor | None, vocab: dict,
              epochs: int, seed: int) -> tuple[nn.Module, dict, list[int], list[dict]]:
    train_set, dev_set, test_set = splits

    # 每个分支都从同一个随机状态出发：A/B 的 Dropout、UNK 行与初始权重才有可比性
    torch.manual_seed(seed)
    model = TextCNN(len(vocab["id_to_token"]), vocab["vector_size"])
    if initial is not None:
        with torch.no_grad():
            # 只覆盖真实词行；PAD 保持全零、UNK 保留与 A 相同的随机初值
            model.embedding.weight[2:].copy_(initial[2:])

    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True,
                              generator=torch.Generator().manual_seed(seed))
    dev_loader = DataLoader(dev_set, batch_size=BATCH_SIZE)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    best_score, best_epoch, best_state = -1.0, 1, None
    history: list[dict] = []
    for epoch in range(1, epochs + 1):
        model.train()
        loss_sum = 0.0
        for inputs, labels in train_loader:
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(inputs), labels)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * labels.size(0)
        dev_score, _ = evaluate(model, dev_loader, loss_fn)
        history.append({"model": name, "epoch": epoch, "train_loss": loss_sum / len(train_set),
                        "dev_loss": dev_score["loss"], "dev_macro_f1": dev_score["macro_f1"]})
        LOG(f"  {name:<11} epoch {epoch}/{epochs}  train_loss {loss_sum / len(train_set):.4f}  "
            f"dev_loss {dev_score['loss']:.4f}  dev_macro_f1 {dev_score['macro_f1']:.4f}")
        if dev_score["macro_f1"] > best_score:
            best_score = dev_score["macro_f1"]
            best_epoch = epoch
            best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}

    model.load_state_dict(best_state)
    test_score, predictions = evaluate(model, DataLoader(test_set, batch_size=BATCH_SIZE), loss_fn)
    return model, {"best_dev_epoch": best_epoch, **test_score}, predictions, history


def plot_curves(history: list[dict], output: Path) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        LOG("  未安装 matplotlib，跳过 curves.png（指标与表格不受影响）。")
        return

    figure, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for name in ("A_random", "B_word2vec"):
        rows = [row for row in history if row["model"] == name]
        epochs = [row["epoch"] for row in rows]
        for axis, key, ylabel in zip(axes, ("train_loss", "dev_macro_f1"),
                                     ("Train loss", "Dev Macro-F1")):
            axis.plot(epochs, [row[key] for row in rows], marker="o", label=name)
            axis.set(xlabel="Epoch", ylabel=ylabel)
            axis.legend()
    figure.suptitle("TextCNN: random init (A) vs Word2Vec init (B)")
    figure.savefig(output, dpi=150)
    plt.close(figure)


# ---------------------------------------------------------------------------
# 六、正式流程
# ---------------------------------------------------------------------------
def load_splits(train_file: Path, dev_file: Path, test_file: Path):
    require_training_file(train_file)
    train = read_reviews(train_file)
    dev = read_reviews(dev_file)
    test = read_reviews(test_file)
    keys = lambda rows: {row.key() for row in rows}

    if keys(train) & (keys(dev) | keys(test)):
        raise ValueError("训练集与开发/测试集存在同文评论；请在实验 1 重新划分，测试集必须严格隔离。")
    # 原始 dev/test 可能重复；保留测试集，把重复条目从开发集剔除
    test_keys = keys(test)
    clean_dev = [row for row in dev if row.key() not in test_keys]
    removed = len(dev) - len(clean_dev)
    for name, rows in (("train", train), ("dev", clean_dev), ("test", test)):
        if {row.label for row in rows} != {1, 2}:
            raise ValueError(f"{name} 必须同时包含负面(1)与正面(2)标签。")
    return train, clean_dev, test, removed


def run(args) -> None:
    LOG("=" * 74)
    LOG("实验 2 · 基于 TextCNN 的文本情感分类（A 随机初始化 / B 实验 1 词向量）")
    LOG("=" * 74)

    train, dev, test, removed = load_splits(args.train_csv, args.dev_csv, args.test_csv)
    vocab, embedding = load_handoff(args.handoff, args.train_csv)
    LOG(f"数据     : train {len(train)} / dev {len(dev)} / test {len(test)}"
        f"（开发集剔除与测试集重复 {removed} 条）")
    LOG(f"词表     : {len(vocab['id_to_token']):,} 个 token（含 PAD/UNK），维度 {vocab['vector_size']}")
    LOG(f"受控参数 : max_len={MAX_LENGTH}, batch={BATCH_SIZE}, kernels={KERNELS}, "
        f"filters={FILTERS}/核, dropout={DROPOUT}, Adam(lr={LEARNING_RATE}), "
        f"epochs={args.epochs}, seed={args.seed}")

    if args.output_dir.exists():
        raise SystemExit(f"输出目录已存在：{args.output_dir}\n请换一个新目录，避免覆盖上一次的实验记录。")
    args.output_dir.mkdir(parents=True)
    splits = tuple(build_dataset(rows, vocab) for rows in (train, dev, test))

    arms = (("A_random", None), ("B_word2vec", embedding))
    models, predictions, history, model_reports = {}, {}, [], {}
    for name, initial in arms:
        LOG(f"\n[训练] {name}")
        model, report, prediction, series = train_arm(
            name, splits, initial, vocab, args.epochs, args.seed
        )
        torch.save(model.state_dict(), args.output_dir / f"{name}.pt")
        models[name], model_reports[name] = model, report
        predictions[name] = prediction
        history.extend(series)

    LOG("\n[结果] 测试集（按开发集 Macro-F1 选出的最佳轮次）")
    LOG(f"  {'模型':<16}{'最佳轮次':>8}{'Accuracy':>12}{'Macro-F1':>12}")
    for name, report in model_reports.items():
        label = "A 随机初始化" if name == "A_random" else "B 实验1词向量"
        LOG(f"  {label:<16}{report['best_dev_epoch']:>8}{report['accuracy']:>12.4f}"
            f"{report['macro_f1']:>12.4f}")
    for name, report in model_reports.items():
        matrix = report["confusion_matrix"]
        LOG(f"  {name} 混淆矩阵（行=真实，列=预测，负/正）：{matrix}")
    if getattr(args, "demo", False):
        LOG("  注意：演示数据只有 24 条训练样本，以上指标只用于验证流程，不代表实验结论。")

    # 误判或两组判断不同的样本，用于课后案例分析
    errors = []
    for review, a, b in zip(test, predictions["A_random"], predictions["B_word2vec"]):
        gold = review.label - 1
        if a == b == gold:
            continue
        tokens = review.tokens()[:MAX_LENGTH]
        errors.append({
            "gold": LABELS[gold], "A": LABELS[a], "B": LABELS[b],
            "title": review.title, "text": review.text,
            "oov_count": sum(token not in vocab["token_to_id"] for token in tokens),
        })

    config = {
        "max_length": MAX_LENGTH, "batch_size": BATCH_SIZE, "kernels": list(KERNELS),
        "filters": FILTERS, "dropout": DROPOUT, "optimizer": "Adam",
        "learning_rate": LEARNING_RATE, "epochs": args.epochs, "seed": args.seed,
        "embedding_size": vocab["vector_size"],
    }
    report = {
        "experiment": "exp02-textcnn",
        "label_order": list(LABELS),
        "counts": {"train": len(train), "dev": len(dev), "test": len(test),
                   "dev_removed_test_overlap": removed},
        "config": config,
        "input_sha256": {name: sha256(path) for name, path in
                         (("train", args.train_csv), ("dev", args.dev_csv),
                          ("test", args.test_csv), ("embedding", Path(args.handoff) / "embedding.npy"))},
        "models": model_reports,
    }
    write_json(args.output_dir / "metrics.json", report)
    write_json(args.output_dir / "vocab.json", vocab)
    write_table(args.output_dir / "history.csv",
                ["model", "epoch", "train_loss", "dev_loss", "dev_macro_f1"], history)
    write_table(args.output_dir / "comparison.csv",
                ["model", "best_dev_epoch", "accuracy", "macro_f1", "negative_f1", "positive_f1"],
                [{"model": name, "best_dev_epoch": item["best_dev_epoch"],
                  "accuracy": round(item["accuracy"], 4), "macro_f1": round(item["macro_f1"], 4),
                  "negative_f1": round(item["per_class"]["negative"]["f1"], 4),
                  "positive_f1": round(item["per_class"]["positive"]["f1"], 4)}
                 for name, item in model_reports.items()])
    write_table(args.output_dir / "errors.csv",
                ["gold", "A", "B", "title", "text", "oov_count"], errors)
    plot_curves(history, args.output_dir / "curves.png")

    LOG(f"\n[输出] {args.output_dir}")
    LOG("  metrics.json / comparison.csv / history.csv / errors.csv / curves.png")
    LOG("  A_random.pt / B_word2vec.pt / vocab.json / training.log")
    LOG(f"  误判或分歧样本：{len(errors)} 条（见 errors.csv）")
    LOG.save(args.output_dir / "training.log")


@torch.inference_mode()
def predict(args) -> None:
    vocab = json.loads((args.output_dir / "vocab.json").read_text(encoding="utf-8"))
    tokens = tokenize(args.text)
    if not tokens:
        raise SystemExit("请输入一条英文评论（至少包含一个英文单词）。")
    inputs = torch.tensor([encode(tokens, vocab)], dtype=torch.long)
    oov = [token for token in tokens[:MAX_LENGTH] if token not in vocab["token_to_id"]]

    print(f"输入：{args.text}")
    print(f"分词：{len(tokens)} 个 token，截断后 {len(tokens[:MAX_LENGTH])} 个；"
          f"未登录词 {len(oov)} 个{('：' + ', '.join(oov)) if oov else ''}")
    for name in ("A_random", "B_word2vec"):
        model = TextCNN(len(vocab["id_to_token"]), vocab["vector_size"])
        model.load_state_dict(torch.load(args.output_dir / f"{name}.pt",
                                         map_location="cpu", weights_only=True))
        probabilities = model.eval()(inputs).softmax(dim=-1)[0]
        label = LABELS[int(probabilities.argmax())]
        detail = " / ".join(f"{name_} {value:.4f}" for name_, value in zip(LABELS, probabilities))
        print(f"  {name:<11}: {label:<8} ({detail})")


# ---------------------------------------------------------------------------
# 七、演示模式：没有 Amazon 数据与实验 1 交接文件时，用内置合成数据自测流程
# ---------------------------------------------------------------------------
DEMO_POSITIVE = [
    ("The screen is very clear and the battery lasts all day.", "Great phone"),
    ("I love this camera; the photos are sharp and the colors are vivid.", "Excellent camera"),
    ("Fast shipping and the product works exactly as described.", "Very satisfied"),
    ("The sound quality is amazing for such a small speaker.", "Big sound"),
    ("Comfortable to wear and the battery life is impressive.", "Love these headphones"),
    ("The build quality feels solid and the price is fair.", "Good value"),
    ("Setup took two minutes and everything worked on the first try.", "Easy setup"),
    ("This laptop is light, quiet and the keyboard is a pleasure to type on.", "Great laptop"),
    ("The picture is bright and the remote is simple to use.", "Nice television"),
    ("Not bad at all, actually better than my old one.", "Better than expected"),
    ("The charger works fine and it charges my phone very quickly.", "Works great"),
    ("I have used it every day for a month and it still looks new.", "Durable"),
    ("The book arrived early and the story kept me reading all night.", "Could not put it down"),
    ("Customer service answered my question in five minutes.", "Helpful support"),
    ("The coffee tastes rich and the machine is easy to clean.", "Good coffee maker"),
    ("The fabric is soft, the fit is right, and the color matches the photo.", "Perfect fit"),
    ("Even though it is cheap, it does not feel cheap at all.", "Surprisingly good"),
    ("The app is fast, stable and easy to navigate.", "Smooth app"),
]
DEMO_NEGATIVE = [
    ("The screen is very clear, but the battery life is terrible.", "Disappointing battery"),
    ("It broke after two weeks and the seller ignores my emails.", "Waste of money"),
    ("The sound is muffled and the volume is far too low.", "Poor sound"),
    ("Arrived scratched and the box was already open.", "Damaged on arrival"),
    ("The app crashes every time I try to upload a photo.", "Unusable"),
    ("The fabric feels rough and the size runs very small.", "Wrong size"),
    ("Battery drains in two hours even when I am not using it.", "Terrible battery"),
    ("The instructions are confusing and half the parts were missing.", "Missing parts"),
    ("It is slow, noisy, and the fan never stops.", "Loud and slow"),
    ("The camera takes blurry pictures even in good light.", "Blurry photos"),
    ("I wanted to like it, but the screen cracked on the first drop.", "Fragile"),
    ("The coffee tastes burnt and the machine leaks water.", "Leaks"),
    ("The charger stopped working after three days.", "Stopped working"),
    ("The keyboard is mushy and two keys are already stuck.", "Bad keyboard"),
    ("Not worth the price; a cheaper model does the same job.", "Overpriced"),
    ("The movie was boring and far too long.", "Boring"),
    ("The book had pages missing and the cover was torn.", "Poor condition"),
    ("The support team never called back and the problem remains.", "No help"),
]


def demo_splits(seed: int) -> tuple[list[Review], list[Review], list[Review]]:
    """按类别分层，保证 train/dev/test 都同时有负面与正面样本。"""
    rng = random.Random(seed)
    positives = [Review(2, title, text) for text, title in DEMO_POSITIVE]
    negatives = [Review(1, title, text) for text, title in DEMO_NEGATIVE]
    rng.shuffle(positives)
    rng.shuffle(negatives)
    splits = []
    for start, size in ((0, 12), (12, 3), (15, 3)):
        rows = positives[start:start + size] + negatives[start:start + size]
        rng.shuffle(rows)
        splits.append(rows)
    return tuple(splits)


def demo_embedding(corpus: list[list[str]], vocab: dict, dimension: int, seed: int) -> np.ndarray:
    """用共现 PPMI + SVD 构造一个小的“先验”矩阵，仅让演示流程能跑通。

    这不是实验 1 的 Word2Vec，只替代交接文件；正式结论必须用 --handoff 的真实词向量。
    """
    index = vocab["token_to_id"]
    size = len(vocab["id_to_token"])
    cooccurrence = np.zeros((size, size), dtype=np.float64)
    for tokens in corpus:
        ids = [index[token] for token in tokens]
        for position, center in enumerate(ids):
            window = ids[max(0, position - 5): position + 6]
            for context in window:
                if context != center:
                    cooccurrence[center, context] += 1.0

    total = cooccurrence.sum()
    rows = cooccurrence.sum(axis=1, keepdims=True)
    columns = cooccurrence.sum(axis=0, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        pmi = np.log((cooccurrence * total) / (rows * columns))
    ppmi = np.nan_to_num(np.maximum(pmi, 0.0))
    left, singular, _ = np.linalg.svd(ppmi, full_matrices=False)
    matrix = left[:, :dimension] * np.sqrt(singular[:dimension])

    rng = np.random.default_rng(seed)
    matrix += rng.normal(0.0, 0.01, matrix.shape)          # 避免低频词出现全零行
    norms = np.linalg.norm(matrix, axis=1)
    matrix *= 2.0 / max(float(norms.mean()), 1e-12)        # 缩放到与 Word2Vec 相近的量级
    matrix[PAD_ID] = 0.0
    matrix[1] = rng.normal(0.0, 0.05, dimension)           # UNK 用固定小随机向量
    return matrix.astype(np.float32)


def write_demo_assets(root: Path, seed: int) -> tuple[Path, Path, Path, Path]:
    """把内置数据写成与正式实验相同的 CSV 和交接目录，后面直接复用 run()。"""
    train, dev, test = demo_splits(seed)
    paths = []
    for name, rows in (("train", train), ("dev", dev), ("test", test)):
        path = root / f"{name}.csv"
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["label", "title", "text"])
            writer.writerows((row.label, row.title, row.text) for row in rows)
        paths.append(path)

    corpus = [row.tokens() for row in train]
    counts = Counter(token for tokens in corpus for token in tokens)
    words = ["<PAD>", "<UNK>"] + [token for token, _ in counts.most_common()]
    vocab = {
        "pad_id": PAD_ID, "unk_id": 1, "id_to_token": words,
        "token_to_id": {token: index for index, token in enumerate(words)},
        "vector_size": 32,
    }
    handoff = root / "window_5"
    handoff.mkdir()
    np.save(handoff / "embedding.npy", demo_embedding(corpus, vocab, 32, seed), allow_pickle=False)
    write_json(handoff / "vocab.json", vocab)
    write_json(handoff / "preprocessing.json", PREPROCESSING)
    write_json(root / "run_manifest.json", {"training_sha256": sha256(paths[0])})
    return paths[0], paths[1], paths[2], handoff


def run_demo(args) -> None:
    LOG("演示模式：内置 36 条合成评论 + 共现 SVD 先验，只用于检查代码流程；")
    LOG("正式实验请去掉 --demo，并传入实验 1 的 window_5 目录。")
    # 用普通权限在系统临时目录建工作区（TemporaryDirectory 会收紧为 0700，
    # 在某些受限环境里反而写不进去），跑完再清理。
    root = Path(tempfile.gettempdir()) / f"exp02-demo-{os.getpid()}-{time.time_ns()}"
    root.mkdir(parents=True)
    try:
        args.train_csv, args.dev_csv, args.test_csv, args.handoff = write_demo_assets(root, args.seed)
        run(args)
    finally:
        shutil.rmtree(root, ignore_errors=True)


# ---------------------------------------------------------------------------
# 八、命令行入口
# ---------------------------------------------------------------------------
def main() -> int:
    parser = argparse.ArgumentParser(description="实验 2：基于 TextCNN 的情感分类")
    sub = parser.add_subparsers(dest="command", required=True)

    train = sub.add_parser("train", help="训练 A/B 两组模型并评估")
    train.add_argument("--train-csv", type=Path, help="训练集 CSV（label,title,text）")
    train.add_argument("--dev-csv", type=Path, help="开发集 CSV，用于按 Macro-F1 选最佳轮次")
    train.add_argument("--test-csv", type=Path, help="测试集 CSV，只在最后评估一次")
    train.add_argument("--handoff", type=Path, help="实验 1 的 window_5 目录")
    train.add_argument("--output-dir", type=Path, required=True, help="输出目录，必须是新目录")
    train.add_argument("--epochs", type=int, default=EPOCHS, help="训练轮数，两组相同")
    train.add_argument("--seed", type=int, default=SEED, help="随机种子，两组相同")
    train.add_argument("--demo", action="store_true", help="用内置合成数据演示完整流程")

    inference = sub.add_parser("predict", help="用训练好的 A/B 模型预测一条新评论")
    inference.add_argument("--output-dir", type=Path, required=True, help="train 的输出目录")
    inference.add_argument("text", help="一条英文评论")

    args = parser.parse_args()
    torch.set_num_threads(2)

    if args.command == "train":
        if args.epochs < 1:
            parser.error("--epochs 至少为 1")
        if args.demo:
            run_demo(args)
        else:
            missing = [name for name in ("train_csv", "dev_csv", "test_csv", "handoff")
                       if getattr(args, name) is None]
            if missing:
                parser.error("缺少参数：" + "、".join("--" + name.replace("_", "-") for name in missing))
            run(args)
    else:
        predict(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
