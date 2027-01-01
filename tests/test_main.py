"""Data, command line and the whole pipeline on a tiny dataset with a random encoder."""
import csv
import json

import numpy as np
import pytest
from PIL import Image
from toy import write_dataset

import main
from spantrust.data.catalog import CATEGORIES, REPORTED, load_test, load_training, select
from spantrust.post_process.heatmaps import overlay
from tools.prepare_visa import convert

FIRST = {"mvtec_ad": "bottle", "visa": "cashew", "mvtec_ad2": "can"}


def run(root, out, dataset="mvtec_ad", *extra):
    return main.main(["--dataset_name", dataset, "--dataset_path", str(root), "--categories", FIRST[dataset],
                      "--k_shot", "1", "2", "--outdir", str(out), "--dry_run", *extra])


@pytest.mark.parametrize("dataset", sorted(FIRST))
def test_the_pipeline_writes_scores_metrics_and_overlays(tmp_path, dataset):
    write_dataset(tmp_path / "data", dataset, FIRST[dataset], seed=1)
    assert run(tmp_path / "data", tmp_path / "out", dataset) == 0
    folder = tmp_path / "out" / "dry_run" / dataset / FIRST[dataset]
    r = json.loads((folder / "k2.json").read_text())
    assert len(r["names"]) == len(r["scores"][0]) == 6 and sum(r["labels"]) == 3
    assert set(main.PRINTED) <= set(r["metrics"][0]) and len(r["supports"]["0"]) == 2
    assert len(list((folder / "maps").glob("k1_*.png"))) == 3
    rows = list(csv.reader(open(tmp_path / "out" / "dry_run" / f"{dataset}.csv")))
    assert [x[1] for x in rows] == ["category", FIRST[dataset], "mean", FIRST[dataset], "mean"]


def test_finished_work_is_kept_and_other_settings_need_another_folder(tmp_path, monkeypatch):
    write_dataset(tmp_path / "data", "mvtec_ad", "bottle", seed=1)
    run(tmp_path / "data", tmp_path / "out")
    monkeypatch.setattr(main, "run_category", lambda *a, **k: pytest.fail("computed twice"))
    run(tmp_path / "data", tmp_path / "out")
    with pytest.raises(SystemExit, match="other settings"):
        run(tmp_path / "data", tmp_path / "out", "mvtec_ad", "--view", "context")


@pytest.mark.parametrize("extra", [("--view", "context"), ("--view", "detail"), ("--image_score", "top1")])
def test_the_ablations_run(tmp_path, extra):
    write_dataset(tmp_path / "data", "mvtec_ad", "bottle", seed=1)
    assert run(tmp_path / "data", tmp_path / "out", "mvtec_ad", *extra) == 0


def test_supports_are_nested_and_separate_from_calibration_images(tmp_path):
    write_dataset(tmp_path, "mvtec_ad", "bottle", seed=1)
    t = load_training("bottle", tmp_path, fraction=0.2, split_seed=0, max_calibration=40)
    held = {r.rel for r in t.calibration}
    assert len(t.pool) == 20 and len(held) == 5
    for seed in range(5):
        four = [r.rel for r in t.support(4, seed)]
        assert four[:1] == [r.rel for r in t.support(1, seed)] and not held & set(four)


def test_every_defective_image_has_a_mask(tmp_path):
    write_dataset(tmp_path, "visa", "cashew", seed=1)
    assert all((r.mask is not None) == bool(r.label) for r in load_test("visa", "cashew", tmp_path))


def test_category_selection():
    assert select("visa", ["reported"]) == list(REPORTED["visa"]) and select("visa", ["all"]) == list(CATEGORIES["visa"])
    with pytest.raises(SystemExit, match="unknown"):
        select("visa", ["bottle"])


@pytest.mark.parametrize("extra", [("--image_res", "100"), ("--k_shot", "5"), ("--pca_ev", "1.5"), ("--limit", "1")])
def test_invalid_arguments_are_refused(tmp_path, extra):
    args = ["--dataset_name", "visa", "--dataset_path", str(tmp_path), *extra]
    with pytest.raises(SystemExit):
        main.settings(main.parser().parse_args(args))


def test_the_overlay_leaves_normal_pixels_untouched():
    image = np.full((4, 4, 3), 100, np.uint8)
    score = np.full((4, 4), 0.4)
    score[1, 2] = 3
    out = overlay(image, score, threshold=1.0)
    assert (out != image).any(-1).sum() == 1 and out[1, 2, 0] > out[1, 2, 2]


def test_visa_is_arranged_like_mvtec_ad(tmp_path):
    raw = tmp_path / "raw"
    for part in ("split_csv", "pcb1/Images", "pcb1/Masks"):
        (raw / part).mkdir(parents=True)
    Image.new("RGB", (8, 8)).save(raw / "pcb1/Images/0.JPG")
    Image.new("RGB", (8, 8)).save(raw / "pcb1/Images/1.JPG")
    mask = np.zeros((8, 8), np.uint8)
    mask[2, 3] = 2
    Image.fromarray(mask).save(raw / "pcb1/Masks/1.png")
    (raw / "split_csv" / "1cls.csv").write_text("object,split,label,image,mask\npcb1,train,normal,pcb1/Images/0.JPG,\n"
                                                "pcb1,test,anomaly,pcb1/Images/1.JPG,pcb1/Masks/1.png\n")
    assert convert(raw, tmp_path / "new") == 2
    assert (tmp_path / "new/pcb1/train/good/0.JPG").is_file() and (tmp_path / "new/pcb1/test/bad/1.JPG").is_file()
    got = np.asarray(Image.open(tmp_path / "new/pcb1/ground_truth/bad/1.png"))
    assert got[2, 3] == 255 and got.sum() == 255
