"""Validate the complete image_id,pred_time submission, using only Python stdlib."""

import argparse
import csv
import re
import sys
from pathlib import Path

from src.clock_recognition.labels import storage_name

ROOT = Path(__file__).resolve().parent
HEADER = "image_id,pred_time"
TIME = re.compile(r"(?:0[1-9]|1[0-2]):[0-5][0-9]")
EXTENSIONS = {".jpg", ".jpeg", ".png"}


def scan_images(folder):
    folder = Path(folder).resolve()
    if not folder.is_dir():
        raise ValueError(f"图片目录不存在 {folder}")
    reverse = {}
    if folder in {(ROOT / "self_test").resolve(), (ROOT / "data/processed/images/test").resolve()}:
        mapping = ROOT / "results/filename_map.csv"
        if mapping.exists():
            with mapping.open(encoding="utf-8", newline="") as stream:
                for row in csv.DictReader(stream):
                    if row["local_name"] != storage_name(row["image_id"]):
                        raise ValueError("本地图片名称映射不一致")
                    reverse[row["local_name"]] = row["image_id"]
    files, errors = {}, []
    for p in folder.rglob("*"):
        if p.is_file() and p.suffix.lower() in EXTENSIONS:
            key = reverse.get(p.name, p.name)
            if key in files:
                errors.append(f"同名冲突 {files[key]} 和 {p}")
            files[key] = p
    if errors:
        raise ValueError("\n".join(errors))
    if not files:
        raise ValueError(f"目录中没有 jpg/jpeg/png 图片 {folder}")
    return dict(sorted(files.items()))


def template_names(path):
    """Accept a BOM on the supplied template only, never on the submission."""
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        if stream.readline().rstrip("\r\n") != HEADER:
            raise ValueError("模板表头必须为 " + HEADER)
        names = []
        for i, row in enumerate(csv.reader(stream, strict=True), 2):
            if len(row) != 2 or not row[0].strip():
                raise ValueError(f"模板第 {i} 行应包含文件名和预测列")
            names.append(row[0])
    return names


def check_csv(path, images, template=None):
    errors, seen = [], {}
    expected = template_names(template) if template is not None else None
    if expected is not None and len(expected) != len(images):
        errors.append(f"模板数据行数 {len(expected)} 与图片数 {len(images)} 不一致")
    count = 0
    with Path(path).open(encoding="utf-8", newline="") as stream:
        if stream.readline().removesuffix("\n").removesuffix("\r") != HEADER:
            errors.append("第 1 行表头必须逐字符等于 " + HEADER)
        reader = csv.reader(stream, strict=True)
        while True:
            line = reader.line_num + 2
            try:
                row = next(reader)
            except StopIteration:
                break
            except csv.Error as exc:
                errors.append(f"第 {line} 行 CSV 语法错误 {exc}")
                continue
            count += 1
            if len(row) != 2:
                errors.append(f"第 {line} 行列数为 {len(row)}，应为 2")
            name, value = (row + ["", ""])[:2]
            if expected is not None and count <= len(expected) and name != expected[count - 1]:
                errors.append(f"第 {line} 行与模板不一致，应为 {expected[count - 1]!r}，实际为 {name!r}")
            if not name.strip():
                errors.append(f"第 {line} 行 image_id 为空")
            elif name not in images:
                errors.append(f"第 {line} 行图片名与原文件不符 {name!r}")
            if name in seen:
                errors.append(f"第 {line} 行 image_id 与第 {seen[name]} 行重复 {name!r}")
            seen.setdefault(name, line)
            if not TIME.fullmatch(value):
                errors.append(f"第 {line} 行 pred_time 为空或不符合 01–12:00–59 范围 {value!r}")
    if count != len(images):
        errors.append(f"图片数 {len(images)} 与 CSV 数据行数 {count} 不一致")
    errors.extend(f"缺少图片 {name!r}" for name in images if name not in seen)
    if errors:
        raise ValueError("\n".join(errors))
    if expected is not None:
        print(f"模板核对通过，{count} 个文件名、后缀及顺序逐行一致")
    print(f"校验通过，图片数={len(images)}，CSV 数据行数={count}，无空值，无重复 image_id，文件名和时间格式均正确")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--csv", required=True, type=Path)
    parser.add_argument("--template", type=Path, help="逐行核对课程模板中的原始文件名和顺序")
    args = parser.parse_args()
    try:
        check_csv(args.csv, scan_images(args.input), args.template)
    except (ValueError, OSError, csv.Error) as exc:
        print(f"校验失败\n{exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
