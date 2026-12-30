import csv

import pytest

from infer import export, format_time, load_predictor
from validate_csv import check_csv, scan_images


def test_recursive_and_format(tmp_path):
    assert format_time(0, 0) == "12:00"
    assert format_time(3, 5) == "03:05"
    assert format_time(11, 59) == "11:59"
    (tmp_path / "sub").mkdir()
    for name in ("sub/z.JpEg", "a.JPG", "时,钟.png", "ignore.txt"):
        (tmp_path / name).touch()
    images = scan_images(tmp_path)
    out = tmp_path / "out.csv"
    export(images, out, lambda files: ["12:00"] * len(files), 2)
    assert list(images) == ["a.JPG", "z.JpEg", "时,钟.png"]
    with out.open(encoding="utf-8", newline="") as f:
        assert list(csv.reader(f)) == [["image_id", "pred_time"]] + [[k, "12:00"] for k in images]
    (tmp_path / "sub/a.JPG").touch()
    with pytest.raises(ValueError, match="同名冲突"):
        scan_images(tmp_path)


@pytest.mark.parametrize("header,row", [
    ("\ufeffimage_id,pred_time", "a.jpg,12:00"),
    ('"image_id",pred_time', "a.jpg,12:00"),
    ("Image_id,pred_time", "a.jpg,12:00"),
    *[("image_id,pred_time", row) for row in
      ["a.jpg,00:00", "a.jpg,1:00", "a.jpg,01:1", "a.jpg,13:00", "a.jpg,12:60",
       "a.jpg,12:０１", "a.jpg,03:05:00", "a.jpg,3:05", "a.jpg,03:05 AM",
       "b.jpg,12:11", "a.jpg,", "a.jpg,03:05,x", "", ",12:00"]],
])
def test_reject_csv(tmp_path, header, row):
    path = tmp_path / "invalid.csv"
    path.write_text(f"{header}\n{row}\n", encoding="utf-8")
    with pytest.raises(ValueError):
        check_csv(path, {"a.jpg": None})


def test_reports_all_and_preserves_previous(tmp_path):
    p = tmp_path / "old.csv"
    p.write_text("image_id,pred_time\na.jpg,01:01\na.jpg,04:60\n", encoding="utf-8")
    old = p.read_bytes()
    with pytest.raises(ValueError) as error:
        check_csv(p, {"a.jpg": None, "b.png": None})
    for key in ("重复", "第 3 行", "b.png", "04:60"):
        assert key in str(error.value)
    with pytest.raises(ValueError):
        export({"a.jpg": None}, p, lambda files: ["00:00"], 64)
    assert old == p.read_bytes()
    with pytest.raises(ValueError, match="权重加载失败"):
        load_predictor(tmp_path / "missing.pth")


def test_course_template_uses_exact_order(tmp_path):
    images = {"a.jpg": None, "b.JPG": None}
    template = tmp_path / "submission_template.csv"
    result = tmp_path / "result.csv"
    header = "image_id,pred_time\n"
    template.write_text(header + "b.JPG,\na.jpg,\n", encoding="utf-8-sig")
    result.write_text(header + "b.JPG,03:05\na.jpg,12:00\n", encoding="utf-8")
    check_csv(result, images, template)
    result.write_text(header + "a.jpg,12:00\nb.JPG,03:05\n", encoding="utf-8")
    with pytest.raises(ValueError, match="第 2 行与模板不一致"):
        check_csv(result, images, template)
    template.write_text(header + "a.jpg,\n", encoding="utf-8")
    with pytest.raises(ValueError, match="模板数据行数"):
        check_csv(result, images, template)
