"""“先下后上”连续改色回归测试。

覆盖本次修复的核心契约：
1. 先在图下方改色换稿、再向上改色时，续算候选稿必须与“同一原图 +
   累计强制色从头 Floyd–Steinberg”逐像素一致；
2. 不应把实际未变色的已打样条带误报为变色（旧 bug 会清空上方检查点）；
3. 回退起点恒为 floor32(最早实际改动行)，回退距离 0..31；
4. 拒绝换稿时原稿的 out/force/err 逐位保留，候选差异仍可取；
5. 旧稿只留摘要：整图与误差缓存的常驻量不随旧稿数量增长。

直接运行：python tests/test_regression.py
（也可被 pytest 收集；不依赖 pytest 本身。）
"""

from __future__ import annotations

import gc
import io
import os
import sys
import weakref

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app import dither as D  # noqa: E402
from app import session as S  # noqa: E402
from app.server import app  # noqa: E402


PASS = 0
FAIL = 0


def check(name: str, cond: bool) -> None:
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  [PASS] {name}")
    else:
        FAIL += 1
        print(f"  [FAIL] {name}")
        raise AssertionError(name)


def make_gray(h: int = 256, w: int = 256, seed: int = 11) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.clip(
        rng.integers(40, 220, (h, w))
        + 30 * np.sin(np.arange(w)[None, :] / 5.0),
        0,
        255,
    ).astype(np.uint8)


# ---------------------------------------------------------------- 引擎层
def test_engine_bottom_then_top() -> None:
    print("test_engine_bottom_then_top")
    gray = make_gray()
    h, w = gray.shape
    f0 = np.zeros((h, w), np.uint8)
    out0, buf = D.dither_full(gray, f0)

    # 第一次：图下方第 240 行
    f1 = f0.copy()
    f1[240, 128] = 1
    out1 = out0.copy()
    s1, out1 = D.dither_resume(gray, f1, {240}, buf, out1)
    check("第一次续算起点 224", s1 == 224)
    check("第一次结果与从头算一致",
          np.array_equal(out1, D.dither_full(gray, f1)[0]))

    # 第二次：向上跳到第 44 行（旧 bug 在这里使用被清零的 pin32 入流）
    f2 = f1.copy()
    f2[44, 120:126] = 1
    out2 = out1.copy()
    s2, out2 = D.dither_resume(gray, f2, {44}, buf, out2)
    check("第二次续算起点 32", s2 == 32)
    check("回退距离 44-32=12 ∈ [0,31]", 0 <= 44 - s2 <= 31)
    expect2, _ = D.dither_full(gray, f2)
    check("先下后上：续算与累计强制色从头算逐像素一致",
          np.array_equal(out2, expect2))
    check("回退带条带 [32,40) 不被误报变色",
          D.first_changed_point(out1, out2, 32, 40) is None)
    pt = D.first_changed_point(out1, out2, 32, 64)
    check("条带 [32,64) 首个变色点为真实的 (44,120)", pt == (44, 120))


def test_engine_random_nonmonotonic_chains() -> None:
    print("test_engine_random_nonmonotonic_chains")
    rng = np.random.default_rng(20261126)
    for trial in range(24):
        h = int(rng.integers(33, 200))
        w = int(rng.integers(17, 160))
        seed = 500 + trial
        rr = np.random.default_rng(seed)
        gray = np.clip(
            rr.integers(0, 256, (h, w), dtype=np.int16)
            + (60 * np.sin(np.arange(w)[None, :] / 7.0 + seed)).astype(np.int16),
            0,
            255,
        ).astype(np.uint8)
        force = np.zeros((h, w), np.uint8)
        out, buf = D.dither_full(gray, force)
        for step in range(6):
            # 交替取底部/顶部，刻意制造向上回退
            r = int(rr.integers(2 * h // 3, h)) if step % 2 == 0 \
                else int(rr.integers(0, h // 3))
            c = int(rr.integers(0, w))
            force = force.copy()
            force[r, c] = int(rr.integers(1, 3))
            out = out.copy()
            start, out = D.dither_resume(gray, force, {r}, buf, out)
            expect, _ = D.dither_full(gray, force)
            check(f"trial{trial}.{step} 起点=floor32({r})",
                  start == (r // 32) * 32)
            check(f"trial{trial}.{step} 回退≤31", 0 <= r - start <= 31)
            check(f"trial{trial}.{step} 逐像素一致",
                  np.array_equal(out, expect))


# ---------------------------------------------------------------- 会话层
def test_session_workflow_and_memory() -> None:
    print("test_session_workflow_and_memory")
    gray = make_gray()
    h, w = gray.shape
    sess = S.create_session(gray)

    # 无条带：下方改色直接接受（旧 bug 下错误网点也会这样成为成稿）
    r = S.evaluate_candidate(sess, 118, 238, 126, 243, "black")
    check("无条带时下方改色被接受", r["accepted"] is True)
    check("续算起点 224", r["resume_start"] == 224)
    rev = S.current_revision(sess)
    check("当前稿等于累计强制色从头算",
          np.array_equal(rev.out, D.dither_full(gray, rev.force)[0]))
    # 弱引用：下一次换稿后，这份旧稿的重型数组必须被释放
    old_err_ref = weakref.ref(rev.err)
    old_out_ref = weakref.ref(rev.out)

    # 登记 1 基 33-40 行 -> [32,40)
    S.add_strip(sess, 32, 40, "回退带")

    # 向上改色：不得误报
    r = S.evaluate_candidate(sess, 110, 44, 120, 47, "white")
    check("向上改色通过条带检查并接受", r["accepted"] is True)
    check("无误报违规", r["violations"] == [])
    check("续算起点 32", r["resume_start"] == 32)
    rev = S.current_revision(sess)
    check("接受稿与从头重算逐像素一致",
          np.array_equal(rev.out, D.dither_full(gray, rev.force)[0]))
    gc.collect()
    check("被取代旧稿的误差缓存不常驻", old_err_ref() is None)
    check("被取代旧稿的整图 out 不常驻", old_out_ref() is None)

    # 条带内部改色 -> 拒绝，并逐位保留原稿数据
    before_id = rev.revision_id
    before_force = rev.force.copy()
    before_out = rev.out.copy()
    before_buf = rev.err._buf.copy()
    r = S.evaluate_candidate(sess, 5, 34, 9, 36, "white")
    check("条带内改色被拒绝", r["accepted"] is False)
    check("给出 1 个违规条带与条带内首点",
          len(r["violations"]) == 1
          and 32 <= r["violations"][0]["first_point"][0] < 40)
    cur = S.current_revision(sess)
    check("拒绝后稿件 id 不变", cur.revision_id == before_id)
    check("拒绝后 force 逐位保留", np.array_equal(cur.force, before_force))
    check("拒绝后 out 逐位保留", np.array_equal(cur.out, before_out))
    check("拒绝后续算缓存逐位保留",
          np.array_equal(cur.err._buf, before_buf))
    check("pending 候选差异数据保留",
          sess.pending is not None and sess.pending.get("preview_out") is not None)

    # 无实际变化的请求不得清掉上次被拒候选
    S.evaluate_candidate(sess, 5, 34, 9, 36, "white")
    check("无变化请求后仍可查看被拒候选",
          sess.pending is not None and sess.pending.get("preview_out") is not None)

    # 删掉条带，连续接受一批改稿，检查常驻重型对象不增长
    S.remove_strip(sess, 0)
    n_before = len(sess.revisions)
    for i, row in enumerate(range(120, 160)):
        rr = S.evaluate_candidate(
            sess, 10 + (i % 60), row, 11 + (i % 60), row + 1, "black"
        )
        check(f"连续改稿 {i} 被接受", rr["accepted"] is True)
        latest = S.current_revision(sess)
        if i % 8 == 7 or i == 39:
            check(f"连续改稿 {i} 当前稿仍与从头算一致",
                  np.array_equal(latest.out,
                                 D.dither_full(gray, latest.force)[0]))
    check("稿件链长度随接受增长", len(sess.revisions) > n_before + 20)
    with_out = [x for x in sess.revisions if x.out is not None]
    with_force = [x for x in sess.revisions if x.force is not None]
    with_err = [x for x in sess.revisions if x.err is not None]
    check("只有当前稿保留整图 out", len(with_out) == 1)
    check("只有当前稿保留累计强制色", len(with_force) == 1)
    check("只有当前稿保留误差缓存", len(with_err) == 1)
    # 本会话稿件链上的重型字节数必须恰好等于“一稿”的上限，
    # 与旧稿数量无关（不受进程内其他测试会话影响）。
    heavy_bytes = sum(
        (x.out.nbytes if x.out is not None else 0)
        + (x.force.nbytes if x.force is not None else 0)
        + (x.err._buf.nbytes if x.err is not None else 0)
        for x in sess.revisions
    )
    one_revision_bytes = (
        h * w * np.dtype(np.uint8).itemsize          # out
        + h * w * np.dtype(np.uint8).itemsize        # force
        + (D.cache_slots(h) + 2) * w * 8             # err float64 物理行
    )
    check("整图+误差缓存常驻字节数不随旧稿数增长",
          heavy_bytes == one_revision_bytes)
    # 旧稿摘要仍完整可序列化
    for x in sess.revisions:
        summ = S.revision_summary(x)
        check("旧稿摘要含 force/buffer_stats",
              isinstance(summ["force"]["total"], int)
              and summ["buffer_stats"]["capacity"] == D.cache_slots(h) + 2)


# ---------------------------------------------------------------- HTTP 层
def test_api_bottom_up_png() -> None:
    print("test_api_bottom_up_png")
    client = app.test_client()
    gray = make_gray(128, 128, seed=3)
    buf = io.BytesIO()
    Image.fromarray(gray, mode="L").save(buf, format="PNG")
    r = client.post(
        "/api/upload",
        data={"image": (io.BytesIO(buf.getvalue()), "g.png")},
        content_type="multipart/form-data",
    )
    check("上传成功", r.status_code == 200)
    sid = r.get_json()["session_id"]

    r = client.post(f"/api/session/{sid}/force",
                    json={"x0": 60, "y0": 118, "x1": 64, "y1": 122,
                          "mode": "black"})
    check("下方改色接受", r.get_json()["result"]["accepted"] is True)

    r = client.post(f"/api/session/{sid}/strips",
                    json={"top_line": 33, "bottom_line": 40})
    check("条带登记", r.status_code == 200)

    r = client.post(f"/api/session/{sid}/force",
                    json={"x0": 40, "y0": 44, "x1": 48, "y1": 47,
                          "mode": "white"})
    body = r.get_json()
    check("向上改色未误报且接受",
          body["result"]["accepted"] is True
          and body["result"]["violations"] == [])

    sess = S.get_session(sid)
    rev = S.current_revision(sess)
    expect, _ = D.dither_full(gray, rev.force)

    out_resp = client.get(f"/api/session/{sid}/image/out")
    out_png = np.array(Image.open(io.BytesIO(out_resp.data)).convert("L"))
    check("成稿预览 PNG 等于通过检查的这一稿",
          np.array_equal(out_png, expect))

    dl = client.get(f"/api/session/{sid}/download")
    dl_png = np.array(Image.open(io.BytesIO(dl.data)).convert("L"))
    check("PNG 下载等于同一稿", np.array_equal(dl_png, expect))

    info = client.get(f"/api/session/{sid}").get_json()
    check("会话信息中旧稿摘要照常返回",
          len(info["revisions"]) >= 2
          and all(x["buffer_stats"] for x in info["revisions"]))


def test_invalid_rect_rejected() -> None:
    print("test_invalid_rect_rejected")
    client = app.test_client()
    r = client.post("/api/sample")
    sid = r.get_json()["session_id"]
    r = client.post(f"/api/session/{sid}/force",
                    json={"x0": -50, "y0": -40, "x1": -10, "y1": -20,
                          "mode": "black"})
    check("完全越界框选返回 400", r.status_code == 400)


if __name__ == "__main__":
    test_engine_bottom_then_top()
    test_engine_random_nonmonotonic_chains()
    test_session_workflow_and_memory()
    test_api_bottom_up_png()
    test_invalid_rect_rejected()
    print(f"\n回归测试完成：{PASS} 通过，{FAIL} 失败")
    sys.exit(1 if FAIL else 0)
