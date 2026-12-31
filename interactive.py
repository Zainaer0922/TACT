"""
通话助理交互式 Web Demo（基于 Gradio）

用法：
    pip install gradio                  # 首次运行需安装
    python interactive.py               # 启动后自动打开浏览器
    python interactive.py --port 8080   # 指定端口

依赖：同目录下的 offline.py（核心方法实现）。
外部服务（大模型、文本向量化、场景识别）均通过环境变量配置，详见 offline.py 顶部说明。
"""

import os
import sys
import json
import time
import random
import traceback
import argparse
import html
from collections import Counter

import requests

# Windows 终端默认 GBK 编码，强制 UTF-8 以支持 emoji / 中文
if sys.stdout and hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

# 确保能导入同目录模块
_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _DIR)

from offline import (
    call_model,
    ReplyModePredictor,
    VectorKBRetriever,
    EmbeddingClient,
    get_preset_type,
    normalize_scene,
    decide_use_rag,
    build_prompt_with_rag,
    build_prompt_without_rag,
    postprocess_shouwei_output,
    postprocess_zhijiechuanda_output,
    fmt_history_full,
    classify_subscene_for_life,
    VALID_MODES,
)

# 突发预设池预处理器为可选依赖；缺失时安全降级为不做预处理。
try:
    from burst_preprocess import BurstPreprocessor
except Exception:
    BurstPreprocessor = None

try:
    import gradio as gr
except ImportError:
    print("=" * 50)
    print("  请先安装 Gradio:  pip install gradio")
    print("=" * 50)
    sys.exit(1)


def _patch_pandas_for_gradio6() -> None:
    """Gradio 队列会调用 infer_objects(copy=False)；兼容 pandas<2.2。"""
    try:
        import inspect

        from pandas.core.generic import NDFrame

        if "copy" in inspect.signature(NDFrame.infer_objects).parameters:
            return
        _orig = NDFrame.infer_objects

        def _infer_objects(self, *args, **kwargs):  # type: ignore[no-untyped-def]
            kwargs.pop("copy", None)
            if args or kwargs:
                return _orig(self, *args, **kwargs)
            return _orig(self)

        NDFrame.infer_objects = _infer_objects  # type: ignore[assignment]
    except Exception:
        pass


_patch_pandas_for_gradio6()


# ═══════════════════════════════════════════════════
#  常量
# ═══════════════════════════════════════════════════
NO_RESPONSE_PATTERNS = [
    "(长时间没有应答)", "（长时间没有应答）",
    "(长时间无应答)", "（长时间无应答）",
]
CONFIRM_ONLINE_REPLIES = [
    "您还在听吗？", "喂？还在吗？", "您还在线吗？",
    "能听到我说话吗？", "喂，您还在吗？", "您能听到我吗？",
]
HANGUP_REPLIES = [
    "看来暂时联系不上您了，先不打扰啦",
    "您这边好像不太方便，我先挂了哈",
    "那我先挂了，有事您再打过来",
    "一直听不到您说话，先这样吧",
    "联系不上您，先挂断了哈",
]

PRESETS = {
    "🔄 自动匹配（实时场景识别）": None,
    "快递 — 放门口":   ("快递", "你的快递到了",  "放门口就行"),
    "外卖 — 放门口":   ("外卖", "你的外卖到了",  "放门口就行，谢谢"),
    "打车 — 马上下来": ("打车", "你叫的车到了",  "好的马上下来"),
    "自定义":          ("",    "",   ""),
}

DEFAULT_POOL_DATA = [
    ["快递", "你的快递到了",  "放门口就行"],
    ["外卖", "你的外卖到了",  "放门口就行，谢谢"],
    ["打车", "你叫的车到了",  "好的马上下来"],
]

DEFAULT_BURST_DATA = [
    ["周末有空吗？想约你去看新上映的电影", "周末我要陪家人，咱们下周末再约电影吧"],
    ["需要你配合处理工作相关事宜", "我现在在忙优先级更高的任务，半小时后联系你"],
]
POOL_DEFAULT_ENTRY = {"trigger_query": "无", "target_response": "无", "label": "未知"}

REGULAR_SCENES = {"takeout", "delivery", "taxi"}
REGULAR_TRIGGER_MAP = {
    "takeout": "你的外卖到了",
    "delivery": "你的快递到了",
    "taxi": "你叫的车到了",
}


def _regular_pool_from_rows(rows):
    """[[场景关键词, 触发话术, 指定回复], ...] → dict，仅保留快递/外卖/打车。"""
    pool = {}
    for row in rows:
        kw = str(row[0] or "").strip()
        if not kw:
            continue
        norm = normalize_scene(kw)
        if norm not in REGULAR_SCENES:
            continue
        tq = str(row[1] or "无").strip()
        tr = str(row[2] or "无").strip()
        pool[norm] = {"trigger_query": tq, "target_response": tr, "label": kw, "scene": norm}
    return pool


def _burst_pool_from_rows(rows):
    """[[触发话术, 指定回复], ...] → list[dict]，突发预设无场景标签。"""
    pool = []
    for row in rows:
        tq = str(row[0] or "").strip()
        tr = str(row[1] or "").strip()
        if tq and tq != "无" and tr and tr != "无":
            pool.append({"trigger_query": tq, "target_response": tr})
    return pool


DEFAULT_SCENE_POOL = _regular_pool_from_rows(DEFAULT_POOL_DATA)
DEFAULT_BURST_POOL = _burst_pool_from_rows(DEFAULT_BURST_DATA)


def _get_burst_candidates(burst_pool):
    """过滤出有效的突发预设候选（trigger_query 非空且非'无'）。"""
    if not burst_pool:
        return []
    return [e for e in burst_pool if e.get("trigger_query", "") not in ("", "无")]


def _format_burst_candidate_summary(candidates):
    """将本轮突发候选池格式化为可读的短摘要（一行）。"""
    if not candidates:
        return "—"
    parts = []
    for i, c in enumerate(candidates, 1):
        tq = (c.get("trigger_query") or "")[:28]
        parts.append(f"{i}.「{tq}」")
    return " ".join(parts) if parts else "—"


def _build_burst_merge_details_html(groups, pairs):
    """把大模型给出的合并分组渲染为可折叠的详情表格（列出原 pair + 合并后话术）。"""
    if not groups or not pairs:
        return ""
    rows = []
    for gi, g in enumerate(groups, 1):
        idxs = g.get("indices") or []
        if not idxs:
            continue
        is_merged = len(idxs) >= 2
        marker = "✅ 合并" if is_merged else "·  保留"
        idx_str = ",".join(str(i) for i in idxs)

        orig_lines = []
        for i in idxs:
            if 1 <= i <= len(pairs):
                p = pairs[i - 1]
                orig_lines.append(
                    f"<div>{i}. <code>{html.escape(p.get('trigger_query', ''))}</code> "
                    f"→ {html.escape(p.get('target_response', ''))}</div>"
                )
        merged_tq = html.escape(g.get("merged_trigger_query") or "")
        merged_tr = html.escape(g.get("merged_target_response") or "")

        rows.append(
            "<tr>"
            f"<td>组 {gi} · {marker}</td>"
            f"<td>原编号: {idx_str}<br>{''.join(orig_lines)}</td>"
            f"<td><b>触发话术</b>: {merged_tq}<br><b>指定回复</b>: {merged_tr}</td>"
            "</tr>"
        )
    if not rows:
        return ""
    return (
        "<details><summary><b>查看本次合并明细</b></summary>"
        "<table style='margin-top:6px;'>"
        "<tr><th style='width:9em;'>分组</th>"
        "<th style='min-width:18em;'>原 pair</th>"
        "<th style='min-width:18em;'>合并结果</th></tr>"
        + "".join(rows)
        + "</table></details>"
    )


# 检索默认参数
TOPK = 3
MAX_UTTS = 6
TOPN = 200
ALPHA_NGRAM = 0.3
BETA_CLUSTER = 0.35
GAMMA_SUBSCENE = 0.2
SCORE_THRESHOLD = 0
NO_RETRIEVAL_MODES = {"直接传达", "收尾"}
ENABLE_MODEL_GATING = True

HANG_SCENE_URL = os.environ.get("SCENE_API_URL", "")  # 可选的外部场景识别服务地址
HANG_SCENE_TIMEOUT = 5


# ═══════════════════════════════════════════════════
#  全局资源（启动时加载一次）
# ═══════════════════════════════════════════════════
retriever: VectorKBRetriever = None          # type: ignore[assignment]
mode_predictor: ReplyModePredictor = None    # type: ignore[assignment]
# 突发预设池预处理器：在「对话开始 + 首轮对话」时异步合并相似 pair。
# 失败/未完成时安全回退到原 pool，不阻塞主链路。
burst_preprocessor = BurstPreprocessor(chat_fn=call_model) if BurstPreprocessor else None


def init_resources():
    global retriever, mode_predictor
    kb_dir = os.path.join(_DIR, "RAG_kb")
    meta_path = os.path.join(kb_dir, "meta_context_clustered.jsonl")
    vec_path = os.path.join(kb_dir, "vectors.npy")

    # 无知识库模式：显式设置 DISABLE_RAG，或未找到向量库文件时自动降级
    disable_rag = os.environ.get("DISABLE_RAG", "").strip().lower() in ("1", "true", "yes")
    kb_available = os.path.exists(meta_path) and os.path.exists(vec_path)

    if disable_rag or not kb_available:
        retriever = None
        if disable_rag:
            print("⚠️ 已通过 DISABLE_RAG 关闭 RAG，跳过向量知识库加载（无知识库模式）")
        else:
            print(f"⚠️ 未找到向量知识库（{kb_dir}），以无知识库模式运行，跳过 RAG 检索")
    else:
        print("⏳ 初始化 Embedding 客户端 ...")
        embed_client = EmbeddingClient(
            base_url=os.environ.get("EMBED_URL", ""),
            api_key=os.environ.get("EMBED_API_KEY", ""),
            model=os.environ.get("EMBED_MODEL", ""),
            timeout=60,
            max_retries=3,
        )
        print("  ✅ Embedding 客户端就绪")

        print("⏳ 加载向量知识库 ...")
        retriever = VectorKBRetriever(
            meta_jsonl=meta_path,
            vectors_npy=vec_path,
            embed_client=embed_client,
            cluster_centroids_path=(
                os.path.join(kb_dir, "context_cluster_centroids.json")
                if BETA_CLUSTER > 0 else None
            ),
            subscene_jsonl=(
                os.path.join(kb_dir, "scene_生活_turn_level.jsonl")
                if GAMMA_SUBSCENE > 0 else None
            ),
        )
        print("  ✅ 向量知识库就绪")

    print("⏳ 初始化模式预测器 ...")
    mode_predictor = ReplyModePredictor()
    print("  ✅ 模式预测器就绪")
    print("\n🚀 所有资源初始化完成，正在启动 Web 界面 ...\n")


# ═══════════════════════════════════════════════════
#  Session 管理
# ═══════════════════════════════════════════════════
SAVE_PATH = os.path.join(_DIR, "interactive_results.jsonl")


def new_session(scene="快递", trigger="你的快递到了", target="放门口就行",
                 auto_scene=False):
    return {
        "scene": scene,
        "trigger_query": trigger,
        "target_response": target,
        "preset_type": get_preset_type(scene, trigger, target),
        "conversation": [],
        "conveyed_by_preset": {},
        "turn_count": 0,
        "total_time": 0.0,
        "ended": False,
        "auto_scene": auto_scene,
        "turn_history": [],
    }


def _status_text(session):
    tc = session["turn_count"]
    tt = session["total_time"]
    if tc == 0:
        return "🟢 就绪"
    s = f"第 {tc} 轮 · 总耗时 {tt:.1f}s · 平均 {tt / tc:.1f}s/轮"
    if session.get("ended"):
        s = "🔴 " + s + " · 对话已结束"
    else:
        s = "🟢 " + s
    return s


def conv_to_chatbot(conv):
    """将内部对话记录转换为 Gradio Chatbot 的 messages 格式。

    始终从 session['conversation'] 重新构建，
    避免 Gradio 内部 ChatbotDataMessages ↔ dict 类型不兼容问题。
    """
    msgs = []
    for turn in conv:
        role = turn.get("role", "")
        content = turn.get("content", "")
        if role == "来电方":
            msgs.append({"role": "user", "content": content})
        elif role == "通话助理" and content:
            msgs.append({"role": "assistant", "content": content})
    return msgs


# ═══════════════════════════════════════════════════
#  场景识别 (HangScene API)
# ═══════════════════════════════════════════════════
def _conv_to_hang_scene_payload(conv, current_query):
    """将 web demo 的 conv 列表转换为 HangScene 所需的 payload。"""
    dialog_history = []
    history = conv[:-2] if len(conv) >= 2 else []
    i = 0
    while i < len(history) - 1:
        if history[i]["role"] == "来电方" and history[i + 1]["role"] == "通话助理":
            dialog_history.append({
                "queries": [history[i]["content"]],
                "answer": history[i + 1]["content"],
            })
            i += 2
        else:
            i += 1
    return {
        "extend": {"callDialogInfo": dialog_history},
        "query": current_query,
    }


def call_hang_scene(conv, current_query):
    """调用外部场景识别服务，返回 (result_dict, elapsed)。

    该服务为可选：未配置 SCENE_API_URL 时直接返回未识别，自动场景分流会安全跳过。
    """
    if not HANG_SCENE_URL:
        return {"error": "scene api not configured"}, 0.0
    payload = _conv_to_hang_scene_payload(conv, current_query)
    t0 = time.time()
    try:
        resp = requests.post(
            HANG_SCENE_URL,
            headers={"Content-Type": "application/json"},
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            timeout=HANG_SCENE_TIMEOUT,
        )
        resp.raise_for_status()
        raw = resp.text
        try:
            result = json.loads(raw)
        except json.JSONDecodeError:
            result = json.loads(raw.encode().decode("unicode_escape"))
        return result, time.time() - t0
    except Exception as e:
        return {"error": str(e)}, time.time() - t0


# ═══════════════════════════════════════════════════
#  核心处理（不依赖 chatbot 传入值）
# ═══════════════════════════════════════════════════
def process_turn(user_msg, session, scene_pool=None, burst_pool=None):
    """
    处理一轮来电方发言。

    Returns
    -------
    (chat_msgs, session, info_markdown, status_text)
    """
    if scene_pool is None:
        scene_pool = DEFAULT_SCENE_POOL
    if burst_pool is None:
        burst_pool = DEFAULT_BURST_POOL
    # 若后台预处理器已经完成合并，则用合并后的池；未完成时返回原 pool（不阻塞）
    raw_burst_pool = burst_pool
    if burst_preprocessor is not None:
        burst_pool = burst_preprocessor.get_current(raw_burst_pool)
    conv = session.get("conversation", [])

    if session.get("ended"):
        return (
            conv_to_chatbot(conv), session,
            "⚠️ 对话已结束，请点击 **↻ 重置** 开始新一轮。",
            _status_text(session),
        )

    user_msg = (user_msg or "").strip()
    if not user_msg:
        return conv_to_chatbot(conv), session, "", _status_text(session)

    # ---- 资源检查 ----
    if mode_predictor is None or retriever is None:
        return (
            conv_to_chatbot(conv), session,
            "### ❌ 资源未初始化\n模式预测器或向量知识库未加载成功，请检查控制台日志。",
            "❌ 资源未就绪",
        )

    # ---- 基本变量 ----
    scene = session["scene"]
    tq = session["trigger_query"]
    tr = session["target_response"]
    preset = session["preset_type"]

    # 添加来电方 + 通话助理占位
    conv.append({"role": "来电方", "content": user_msg})
    conv.append({"role": "通话助理", "content": ""})
    i = len(conv) - 1          # 助理轮索引
    session["turn_count"] += 1

    # pipeline 所需的 internal 对象
    internal = {
        "scene": scene,
        "trigger_query": tq,
        "target_response": tr,
        "preset_type": preset,
        "conversation_id": "interactive",
        "record_id": "interactive",
        "call_reason": "",
        "conversation": conv,
    }

    info = []   # 组装成 Markdown

    try:
        # ════════════ 规则处理：长时间没有应答 ════════════
        is_no_resp = any(p in user_msg for p in NO_RESPONSE_PATTERNS)

        if is_no_resp:
            consecutive = 0
            for j in range(i - 1, -1, -1):
                prev = conv[j]
                if prev.get("role") == "通话助理":
                    continue
                if any(p in prev.get("content", "") for p in NO_RESPONSE_PATTERNS):
                    consecutive += 1
                else:
                    break
            # consecutive 已包含当前轮（因为当前来电方 turn 已被 append 到 conv）

            hang = consecutive >= 3
            reply = random.choice(HANGUP_REPLIES if hang else CONFIRM_ONLINE_REPLIES)
            conv[-1]["content"] = reply

            session.setdefault("turn_history", []).append({
                "user_msg": user_msg, "reply": reply,
                "predicted_mode": "收尾", "detected_scene": "—",
                "norm_scene": "", "is_conflict": False,
                "is_match": False, "is_conveyed": False,
                "preset_type": preset, "use_rag": False,
                "rag_reason": "规则直出", "n_fewshot": 0,
                "time_total": 0.0, "hang_up": "是" if hang else "否",
                "burst_candidate_summary": "—",
                "matched_burst_idx": -1,
                "intent_related_idx": -1,
                "solidify_match": "—",
            })

            info += [
                "### ⚡ 规则直出（跳过模型）",
                f"- **模式**: 收尾",
                f"- **原因**: 长时间没有应答（连续 {consecutive} 次）",
                f"- **回复策略**: {'挂断 📵' if hang else '确认在线'}",
                f"- **耗时**: 0.0s",
            ]
            if hang:
                session["ended"] = True
                info.append("\n---\n📵 **通话助理挂断了电话**")

            return conv_to_chatbot(conv), session, "\n".join(info), _status_text(session)

        # ════════════ Step 0 — 场景识别 + 预设分流 ════════════
        hs_result, time_scene = call_hang_scene(conv, user_msg)
        detected_scene = hs_result.get("scene", "—") if "error" not in hs_result else "接口异常"

        burst_matched_entry = None
        use_burst = False
        is_regular_no_response = False
        is_tentative = False

        if session.get("auto_scene") and detected_scene not in ("—", "接口异常"):
            norm_scene = normalize_scene(detected_scene)

            if norm_scene in REGULAR_SCENES:
                pool_entry = scene_pool.get(norm_scene, POOL_DEFAULT_ENTRY)
                has_regular_response = (
                    pool_entry.get("target_response", "") not in ("", "无")
                )
                is_tentative = pool_entry.get("tentative", False)
                if has_regular_response:
                    scene = norm_scene
                    tq = pool_entry["trigger_query"]
                    tr = pool_entry["target_response"]
                    # 意图关联/空行补位绑到场景池时 _bind 写的是「常规预设」；下轮若仅用
                    # get_preset_type，「外卖到了」等会落到「突发预设」，与产品不符
                    if pool_entry.get("regular_route"):
                        preset = "常规预设"
                    else:
                        preset = get_preset_type(scene, tq, tr)
                else:
                    scene = norm_scene
                    tq = "无"
                    tr = "无"
                    preset = "无预设"
                    use_burst = True
                    is_regular_no_response = True
            else:
                scene = norm_scene
                tq = "无"
                tr = "无"
                preset = "无预设"
                use_burst = True

            session.update(scene=scene, trigger_query=tq,
                           target_response=tr, preset_type=preset)
            internal.update(scene=scene, trigger_query=tq,
                            target_response=tr, preset_type=preset)

        conveyed_map = session.get("conveyed_by_preset") or {}
        is_conveyed = conveyed_map.get(tq, 0)

        burst_candidates_for_predict = None
        if use_burst:
            burst_candidates_for_predict = [
                c for c in _get_burst_candidates(burst_pool)
                if conveyed_map.get(c["trigger_query"], 0) == 0
            ] or None

        # ════════════ Step 1 — 模式预测 ════════════
        ctx = list(conv[:i])
        t0 = time.time()
        (predicted_mode, is_conflict, is_conveyed, is_match,
         matched_burst_idx, intent_related_idx) = mode_predictor.predict(
            context_until_caller=ctx,
            scene=scene,
            trigger_query=tq,
            target_response=tr,
            preset_type=preset,
            caller_msg=user_msg,
            is_conveyed=is_conveyed if is_conveyed == 1 else None,
            burst_candidates=burst_candidates_for_predict,
            enable_intent_match=is_regular_no_response,
            broaden_match=is_tentative,
        )
        time_mode = time.time() - t0
        # 冲突信号：见 ReplyModePredictor（仅「常规+未传达」时可能非0）；本函数内不再二次覆盖
        is_conflict_m1 = is_conflict

        # tentative：仅当「与触发query语义相似」时落地为正式 pair；不因冲突模型结果清空场景池，
        # 续轮由模式预测在已有 tq/tr（含突发预设/常规）下自然选择模式。
        if is_tentative and is_match == 1:
            pool_entry.pop("tentative", None)

        def _bind_burst_to_scene(entry, as_regular, tentative=False):
            """将突发 pair 绑定到当前场景，更新 session/internal。"""
            nonlocal tq, tr, preset, is_conveyed
            tq = entry["trigger_query"]
            tr = entry["target_response"]
            if as_regular:
                preset = "常规预设"
                pool_data = {
                    "trigger_query": tq,
                    "target_response": tr,
                    "label": pool_entry.get("label", detected_scene),
                    "scene": normalize_scene(scene),
                    "regular_route": True,
                }
                if tentative:
                    pool_data["tentative"] = True
                scene_pool[normalize_scene(scene)] = pool_data
                is_conveyed = conveyed_map.get(tq, 0)
            else:
                preset = get_preset_type(scene, tq, tr)
                is_conveyed = 0
            session.update(trigger_query=tq, target_response=tr, preset_type=preset)
            internal.update(trigger_query=tq, target_response=tr, preset_type=preset)

        solidify_desc = "未坐实（无有效突发编号或意图关联，或未启用突发候选）"
        if burst_candidates_for_predict and 1 <= matched_burst_idx <= len(burst_candidates_for_predict):
            burst_matched_entry = burst_candidates_for_predict[matched_burst_idx - 1]
            _ar = is_regular_no_response
            _bind_burst_to_scene(burst_matched_entry, as_regular=_ar)
            tq_s = (burst_matched_entry.get("trigger_query") or "")[:32]
            solidify_desc = (
                f"突发第{matched_burst_idx}条「{tq_s}」→ "
                f"{'已写入场景池·按常规预设引导' if _ar else '已绑定话术·按突发预设类型'}"
            )

        elif (is_regular_no_response
              and burst_candidates_for_predict
              and 1 <= intent_related_idx <= len(burst_candidates_for_predict)):
            # 意图关联：绑定为临时常规预设，本轮目标引导，下一轮验证
            intent_entry = burst_candidates_for_predict[intent_related_idx - 1]
            _bind_burst_to_scene(intent_entry, as_regular=True, tentative=True)
            predicted_mode = "目标引导"
            tq_s = (intent_entry.get("trigger_query") or "")[:32]
            solidify_desc = (
                f"意图第{intent_related_idx}条「{tq_s}」→ "
                f"临时写入场景池(待下轮验证)"
            )

        if predicted_mode == "直接传达" and is_conveyed == 0:
            conveyed_map[tq] = 1
        else:
            conveyed_map[tq] = is_conveyed
        session["conveyed_by_preset"] = conveyed_map
        if predicted_mode not in VALID_MODES:
            predicted_mode = "协商"

        # ════════════ Step 2 — 检索门控 ════════════
        # 无知识库模式（retriever 未加载）：直接跳过门控与检索
        if retriever is None:
            use_rag, rag_reason, time_gate = False, "无知识库模式，跳过检索", 0.0
        else:
            t0 = time.time()
            hist_gating = fmt_history_full(conv, i - 1)
            use_rag, rag_reason = decide_use_rag(
                scene=scene,
                mode=predicted_mode,
                history_text=hist_gating,
                caller_msg=user_msg,
                target_response=tr,
                no_retrieval_modes=NO_RETRIEVAL_MODES,
                enable_model_gating=ENABLE_MODEL_GATING,
            )
            time_gate = time.time() - t0

        # ════════════ Step 3a — 子场景预测（仅开启 RAG 的生活场景） ════════════
        t0 = time.time()
        subscene = None
        if use_rag and GAMMA_SUBSCENE > 0 and normalize_scene(scene) == "生活":
            history_text_for_sub = fmt_history_full(conv, i - 1)
            subscene = classify_subscene_for_life(history_text_for_sub, user_msg)
        time_subscene = time.time() - t0

        # ════════════ Step 3b — RAG 检索 ════════════
        fewshot_list = []
        if use_rag and retriever:
            t0 = time.time()
            prompt, fewshot_list, _, _ = build_prompt_with_rag(
                internal, conv, i, predicted_mode, retriever,
                topk=TOPK, max_utts=MAX_UTTS, exclude_self=False,
                topn=TOPN, alpha_ngram=ALPHA_NGRAM,
                beta_cluster=BETA_CLUSTER, gamma_subscene=GAMMA_SUBSCENE,
                score_threshold=SCORE_THRESHOLD,
                query_subscene=subscene,
            )
            time_search = time.time() - t0
        else:
            t0 = time.time()
            prompt = build_prompt_without_rag(internal, conv, i, predicted_mode)
            time_search = time.time() - t0

        # ════════════ Step 4 — 生成回复 ════════════
        t0 = time.time()
        raw_reply = call_model(prompt)
        time_gen = time.time() - t0

        # 后处理
        hang = False
        if predicted_mode == "收尾":
            clean_reply, hang_str = postprocess_shouwei_output(raw_reply)
            hang = (hang_str == "是")
        elif predicted_mode == "直接传达":
            clean_reply = postprocess_zhijiechuanda_output(raw_reply)
        else:
            clean_reply = (raw_reply or "").strip()

        conv[-1]["content"] = clean_reply
        time_total = time_scene + time_mode + time_gate + time_subscene + time_search + time_gen
        session["total_time"] += time_total

        burst_cand_summary = _format_burst_candidate_summary(
            burst_candidates_for_predict
        )
        session.setdefault("turn_history", []).append({
            "user_msg": user_msg, "reply": clean_reply,
            "predicted_mode": predicted_mode,
            "detected_scene": detected_scene,
            "norm_scene": scene if session.get("auto_scene") else "",
            "is_conflict": bool(is_conflict_m1),
            "is_match": bool(is_match),
            "is_conveyed": bool(is_conveyed),
            "preset_type": preset,
            "use_rag": bool(use_rag), "rag_reason": rag_reason,
            "n_fewshot": len(fewshot_list),
            "time_total": round(time_total, 3),
            "hang_up": "是" if hang else "否",
            "burst_candidate_summary": burst_cand_summary,
            "matched_burst_idx": int(matched_burst_idx),
            "intent_related_idx": int(intent_related_idx),
            "solidify_match": solidify_desc,
        })

        # ---- 组装详情 Markdown ----
        emoji_map = {
            "直接传达": "🟢", "信息挖掘": "🔵",
            "目标引导": "🟣", "协商": "🟡", "收尾": "🔴",
        }
        em = emoji_map.get(predicted_mode, "⚪")

        info.append(f"### {em} 模式: {predicted_mode}")

        n_fewshot = len(fewshot_list)
        rag_tag = f"✅ 开启 → {n_fewshot} 个示例" if use_rag else "❌ 关闭"

        conflict_v = "⚠️ 是" if is_conflict_m1 else "否"
        match_v = "✅ 是" if is_match else "否"
        conveyed_v = "✅ 是" if is_conveyed else "否"
        burst_cand_one_line = html.escape(burst_cand_summary)
        idx_line = (
            f"突发编号 = {matched_burst_idx}，意图关联 = {intent_related_idx}"
        )
        solidify_one_line = html.escape(solidify_desc)
        if session.get("auto_scene") and detected_scene not in ("—", "接口异常"):
            norm_det = normalize_scene(detected_scene)
            pool_entry = scene_pool.get(norm_det)
            scene_display = f"<b>{pool_entry['label']}</b>" if pool_entry else f"<b>{detected_scene}</b>"
        else:
            scene_display = f"<b>{detected_scene}</b>"

        info.append(
            '<div style="display:flex; gap:2em; flex-wrap:wrap;">'
            "<table>"
            "<tr><th>信号</th><th>结果</th></tr>"
            f"<tr><td>识别场景</td><td>{scene_display}</td></tr>"
            f"<tr><td>匹配话术</td><td>{tq}</td></tr>"
            f"<tr><td>匹配回复</td><td>{tr}</td></tr>"
            f"<tr><td>预设类型</td><td>{preset}</td></tr>"
            f"<tr><td>是否冲突</td><td>{conflict_v}</td></tr>"
            f"<tr><td>是否语义匹配</td><td>{match_v}</td></tr>"
            f"<tr><td>是否传达</td><td>{conveyed_v}</td></tr>"
            f"<tr><td>突发候选</td><td>{burst_cand_one_line}</td></tr>"
            f"<tr><td>候选匹配(模型编号)</td><td>{html.escape(idx_line)}</td></tr>"
            f"<tr><td>坐实匹配</td><td>{solidify_one_line}</td></tr>"
            f"<tr><td>RAG</td><td>{rag_tag}</td></tr>"
            "</table>"
            "<table>"
            "<tr><th>阶段</th><th>耗时</th></tr>"
            f"<tr><td>场景识别</td><td>{time_scene:.2f}s</td></tr>"
            f"<tr><td>模式预测(含突发匹配)</td><td>{time_mode:.2f}s</td></tr>"
            f"<tr><td>检索门控</td><td>{time_gate:.2f}s</td></tr>"
            f"<tr><td>子场景预测</td><td>{time_subscene:.2f}s</td></tr>"
            f"<tr><td>RAG 检索</td><td>{time_search:.2f}s</td></tr>"
            f"<tr><td>生成回复</td><td>{time_gen:.2f}s</td></tr>"
            f"<tr><td><b>合计</b></td><td><b>{time_total:.2f}s</b></td></tr>"
            "</table>"
            "</div>"
        )

        info.append(f"\n**门控原因**: {rag_reason}")

        if subscene:
            info.append(f"**子场景**: {subscene}")

        if burst_preprocessor is not None:
            preproc_meta = burst_preprocessor.last_meta or {}
            preproc_status = preproc_meta.get("status")
            if preproc_status == "ok" and preproc_meta.get("n_input"):
                merged_groups = [
                    g for g in (preproc_meta.get("groups") or [])
                    if len(g.get("indices", [])) >= 2
                ]
                if merged_groups:
                    info.append(
                        f"**突发预处理**: 已将 {preproc_meta['n_input']} 条 pair 合并为 "
                        f"{preproc_meta['n_output']} 组（合并 {len(merged_groups)} 组，耗时 "
                        f"{preproc_meta.get('elapsed', 0):.2f}s）"
                    )
                    info.append(
                        _build_burst_merge_details_html(
                            preproc_meta.get("groups") or [],
                            preproc_meta.get("pairs") or [],
                        )
                    )
                else:
                    info.append(
                        f"**突发预处理**: 已分析 {preproc_meta['n_input']} 条 pair，"
                        f"无可合并组（耗时 {preproc_meta.get('elapsed', 0):.2f}s）"
                    )
            elif preproc_status == "running":
                info.append("**突发预处理**: 后台合并进行中（本轮使用原池）")
            elif preproc_status == "failed":
                info.append(
                    f"**突发预处理**: 合并失败（{preproc_meta.get('reason')}），本轮使用原池"
                )

        if fewshot_list:
            info.append("")
            info.append("---")
            info.append("### 📚 RAG 检索到的相似示例")
            for fs_idx, fs_text in enumerate(fewshot_list, 1):
                info.append(f"\n<details><summary><b>示例 {fs_idx}</b></summary>\n")
                info.append(f"```\n{fs_text}\n```")
                info.append("\n</details>")

        if hang:
            session["ended"] = True
            info.append("\n---\n📵 **通话助理挂断了电话**")

        return conv_to_chatbot(conv), session, "\n".join(info), _status_text(session)

    except Exception:
        # 在通话助理占位轮写入错误提示
        if conv and conv[-1].get("role") == "通话助理":
            conv[-1]["content"] = "⚠️ 处理出错，请查看下方详情"
        tb_str = traceback.format_exc()
        info.append(f"### ❌ 处理出错\n```\n{tb_str}\n```")
        return conv_to_chatbot(conv), session, "\n".join(info), "❌ 出错"


# ═══════════════════════════════════════════════════
#  历史记录 & 保存
# ═══════════════════════════════════════════════════
def _build_history_html(session):
    history = session.get("turn_history", [])
    if not history:
        return "*暂无对话历史*"
    rows = []
    for idx, t in enumerate(history):
        conflict = "是" if t["is_conflict"] else "否"
        match = "是" if t["is_match"] else "否"
        conveyed = "是" if t["is_conveyed"] else "否"
        rag = f'{t["n_fewshot"]}例' if t["use_rag"] else "否"
        bc = t.get("burst_candidate_summary") or "—"
        if len(bc) > 40:
            bc = bc[:40] + "…"
        bi = t.get("matched_burst_idx", -1)
        ii = t.get("intent_related_idx", -1)
        idx_cell = f"突{bi}/意{ii}"
        sol = t.get("solidify_match") or "—"
        if len(sol) > 36:
            sol = sol[:36] + "…"
        rows.append(
            f"<tr><td>{idx+1}</td>"
            f"<td>{html.escape(t['user_msg'][:30])}</td>"
            f"<td>{html.escape(t['reply'][:30])}</td>"
            f"<td>{t['predicted_mode']}</td>"
            f"<td>{html.escape(str(t.get('detected_scene', '—')))}</td>"
            f"<td>{conflict}</td><td>{match}</td><td>{conveyed}</td>"
            f"<td title=\"{html.escape(t.get('burst_candidate_summary') or '', quote=True)}\">"
            f"{html.escape(bc)}</td>"
            f"<td>{idx_cell}</td>"
            f"<td title=\"{html.escape(t.get('solidify_match') or '', quote=True)}\">"
            f"{html.escape(sol)}</td>"
            f"<td>{rag}</td>"
            f"<td>{t['time_total']:.1f}s</td></tr>"
        )
    return (
        "<table>"
        "<tr><th>#</th><th>来电方</th><th>助理回复</th>"
        "<th>模式</th><th>场景</th><th>冲突</th><th>匹配</th><th>传达</th>"
        "<th>突发候选</th><th>编号</th><th>坐实</th>"
        "<th>RAG</th><th>耗时</th></tr>"
        + "".join(rows)
        + "</table>"
    )


def _build_save_record(
    session,
    dialogue_satisfaction,
    target_completed,
    scene_pool,
    user_name="",
    selected_pair="",
):
    history = session.get("turn_history", [])
    scene_counts = Counter(
        t["norm_scene"] for t in history if t.get("norm_scene")
    )
    if scene_counts:
        top_scene = scene_counts.most_common(1)[0][0]
    else:
        top_scene = session.get("scene", "")
    pool_entry = scene_pool.get(top_scene, POOL_DEFAULT_ENTRY)
    selected_query, selected_answer, selected_scene = _parse_pair_selection(selected_pair)
    if target_completed == "本次无目标":
        target_query = "无"
        target_answer = "无"
        target_scene = top_scene
    else:
        target_query = selected_query or pool_entry["trigger_query"]
        target_answer = selected_answer or pool_entry["target_response"]
        target_scene = selected_scene or top_scene

    conversation = []
    for t in history:
        conversation.append({"role": "来电方", "content": t["user_msg"]})
        conversation.append({
            "role": "通话助理",
            "content": t["reply"],
            "reply_mode": t["predicted_mode"],
            "model_reply": t["reply"],
            "hang_up": t["hang_up"],
            "detected_scene": t.get("detected_scene", ""),
            "is_conflict": t["is_conflict"],
            "is_match": t["is_match"],
            "is_conveyed": t["is_conveyed"],
            "preset_type": t["preset_type"],
            "use_rag": t["use_rag"],
            "rag_reason": t["rag_reason"],
            "n_fewshot": t["n_fewshot"],
        })

    record = {
        "record_id": f"interactive_{int(time.time())}",
        "dialogue_satisfaction": float(dialogue_satisfaction),
        "target_completed": target_completed,
        "scene": target_scene,
        "trigger_query": target_query,
        "target_response": target_answer,
        "conversation": conversation,
        "total_turns": len(history),
    }
    if user_name:
        record["user_name"] = user_name
    return record


def _pair_option_value(query="", answer="", scene=""):
    return json.dumps(
        {
            "trigger_query": query or "",
            "target_answer": answer or "",
            "scene": scene or "",
        },
        ensure_ascii=False,
        sort_keys=True,
    )


def _parse_pair_selection(value):
    if not value:
        return "", "", ""
    try:
        data = json.loads(str(value))
    except Exception:
        return "", "", ""
    if not isinstance(data, dict):
        return "", "", ""
    return (
        str(data.get("trigger_query", "") or "").strip(),
        str(data.get("target_answer", "") or "").strip(),
        str(data.get("scene", "") or "").strip(),
    )


def _build_pair_choices(pool_tuple, session=None):
    regular_pool, burst_pool = pool_tuple
    choices = [("空（本次无目标/不选择 pair）", "")]
    seen = set()

    for scene_key, entry in (regular_pool or {}).items():
        query = str(entry.get("trigger_query", "") or "").strip()
        answer = str(entry.get("target_response", "") or "").strip()
        if not query or not answer or query == "无" or answer == "无":
            continue
        scene = str(entry.get("scene") or scene_key or "").strip()
        value = _pair_option_value(query, answer, scene)
        if value in seen:
            continue
        seen.add(value)
        label = str(entry.get("label") or scene or "常规").strip()
        choices.append((f"{label} | {query} → {answer}", value))

    for entry in (burst_pool or []):
        query = str(entry.get("trigger_query", "") or "").strip()
        answer = str(entry.get("target_response", "") or "").strip()
        if not query or not answer or query == "无" or answer == "无":
            continue
        value = _pair_option_value(query, answer, "")
        if value in seen:
            continue
        seen.add(value)
        choices.append((f"突发 | {query} → {answer}", value))

    if session:
        query = str(session.get("trigger_query", "") or "").strip()
        answer = str(session.get("target_response", "") or "").strip()
        scene = str(session.get("scene", "") or "").strip()
        if query and answer and query != "无" and answer != "无":
            value = _pair_option_value(query, answer, scene)
            if value not in seen:
                choices.append((f"当前识别 | {query} → {answer}", value))
    return choices


def _selected_pair_update(session, pool_tuple):
    choices = _build_pair_choices(pool_tuple, session=session)
    current_value = ""
    query = str(session.get("trigger_query", "") or "").strip()
    answer = str(session.get("target_response", "") or "").strip()
    scene = str(session.get("scene", "") or "").strip()
    if query and answer and query != "无" and answer != "无":
        candidate = _pair_option_value(query, answer, scene)
        if any(value == candidate for _, value in choices):
            current_value = candidate
    return gr.update(choices=choices, value=current_value)


# ═══════════════════════════════════════════════════
#  Gradio UI
# ═══════════════════════════════════════════════════
CUSTOM_CSS = """
footer { display: none !important; }
"""

# 使用系统字体主题，避免依赖外部字体 CDN
_SYSTEM_FONTS = ["ui-sans-serif", "system-ui", "-apple-system",
                 "BlinkMacSystemFont", "Segoe UI", "PingFang SC",
                 "Microsoft YaHei", "sans-serif"]
_MONO_FONTS   = ["ui-monospace", "SFMono-Regular", "Menlo", "Consolas",
                 "Liberation Mono", "monospace"]

def _make_theme():
    """构建不依赖 Google Fonts 的 Soft 主题"""
    try:
        return gr.themes.Soft(font=_SYSTEM_FONTS, font_mono=_MONO_FONTS)
    except Exception:
        # 如果 Gradio 版本太老不支持 font 参数，则用默认主题
        return gr.themes.Soft()


def build_app():
    theme = _make_theme()

    with gr.Blocks(title="通话助理 Demo") as app:

        _AUTO_KEY = "🔄 自动匹配（实时场景识别）"
        session = gr.State(new_session(auto_scene=True))

        # ── 标题 ──
        gr.Markdown("# 📞 通话助理交互式 Demo")

        # ════════ 对话人 ════════
        user_name_tb = gr.Textbox(
            label="对话人", placeholder="输入你的名字（保存记录时会附带此信息）",
            scale=1,
        )

        # ════════ 顶部：场景设置 ════════
        with gr.Row():
            preset_dd = gr.Dropdown(
                choices=list(PRESETS.keys()),
                value=_AUTO_KEY,
                label="快捷预设",
                interactive=True,
                scale=2,
            )
            scene_tb = gr.Textbox(label="场景", value="（自动）", scale=1,
                                  interactive=False)
            trigger_tb = gr.Textbox(label="触发话术", value="（自动）", scale=2,
                                    interactive=False)
            target_tb = gr.Textbox(label="指定信息", value="（自动）", scale=2,
                                   interactive=False)
            apply_btn = gr.Button("▶ 应用", variant="primary", scale=1)
            reset_btn = gr.Button("↻ 重置", scale=1)

        pool_state = gr.State((dict(DEFAULT_SCENE_POOL), list(DEFAULT_BURST_POOL)))

        with gr.Accordion("场景预设池（可自定义）", open=False):
            gr.Markdown("**常规预设**（快递/外卖/打车）")
            regular_df = gr.Dataframe(
                headers=["场景关键词", "触发话术", "指定回复"],
                datatype=["str", "str", "str"],
                value=DEFAULT_POOL_DATA,
                row_count=(len(DEFAULT_POOL_DATA), "dynamic"),
                col_count=(3, "fixed"),
                interactive=True,
            )
            gr.Markdown("**突发预设**（无场景标签，由模型判断是否命中）  清空某行即可删除")
            burst_df = gr.Dataframe(
                headers=["触发话术", "指定回复"],
                datatype=["str", "str"],
                value=DEFAULT_BURST_DATA,
                row_count=(len(DEFAULT_BURST_DATA), "dynamic"),
                col_count=(2, "fixed"),
                interactive=True,
            )
            with gr.Row():
                burst_add_btn = gr.Button("+ 新增突发预设", size="sm")
                pool_restore_btn = gr.Button("恢复默认", size="sm")

        # ════════ 中部：聊天区（全宽） ════════
        chatbot = gr.Chatbot(
            label="对话记录",
            height=420,
            placeholder="📞 通话助理已就绪，在下方输入来电者说的话开始对话",
        )
        status_bar = gr.Markdown("🟢 就绪 · 自动场景识别 · 链路：场景识别 → 模式预测 → 检索门控 → RAG 检索 → 生成回复")

        with gr.Row():
            msg_tb = gr.Textbox(
                placeholder="输入来电者说的话，按 Enter 发送 ...",
                show_label=False,
                scale=6,
            )
            send_btn = gr.Button("发送", variant="primary", scale=1)
            no_resp_btn = gr.Button("📵 无应答", scale=1)
            hangup_btn = gr.Button("☎️ 用户挂断", variant="stop", scale=1)

        # ════════ 打分 & 保存（对话结束后可见） ════════
        with gr.Row(visible=False) as score_row:
            satisfaction_radio = gr.Radio(
                label="对话满意度",
                choices=["0", "0.5", "1"],
                value="1",
                scale=2,
            )
            target_completed_radio = gr.Radio(
                label="目标是否完成",
                choices=["是", "否", "本次无目标"],
                value="是",
                scale=3,
            )
            selected_pair_dd = gr.Dropdown(
                label="本条测试 pair（保存前可手动选择）",
                choices=_build_pair_choices((dict(DEFAULT_SCENE_POOL), list(DEFAULT_BURST_POOL))),
                value="",
                scale=5,
            )
            save_btn = gr.Button("💾 保存结果", variant="primary", scale=1)
        save_status = gr.Markdown(value="", visible=False)

        # ════════ 底部：本轮处理详情 ════════
        gr.Markdown("### 📊 本轮处理详情")
        turn_info = gr.Markdown(value="*等待来电方发言 ...*")

        with gr.Accordion("📋 对话历史决策记录", open=False):
            history_md = gr.Markdown(value="*暂无对话历史*")

        # ─────── 辅助：统一构建发送后的返回值 ───────
        _send_outputs = [chatbot, session, turn_info, status_bar, msg_tb,
                         history_md, selected_pair_dd, score_row, save_status]

        def _after_turn(sess, ch, inf, st, pool_tuple=None, clear_input=True):
            """把 process_turn 的结果 + 历史 + 挂断可见性包装为统一输出。"""
            if pool_tuple is None:
                pool_tuple = (dict(DEFAULT_SCENE_POOL), list(DEFAULT_BURST_POOL))
            hist = _build_history_html(sess)
            ended = sess.get("ended", False)
            return (
                ch, sess, inf, st,
                "" if clear_input else gr.update(),
                hist,
                _selected_pair_update(sess, pool_tuple),
                gr.update(visible=ended),
                gr.update(visible=False, value=""),
            )

        # ─────── 事件绑定 ───────

        # 1) 预设下拉 → 填充文本框 + 自动重置 session
        _reset_outputs = [scene_tb, trigger_tb, target_tb,
                          chatbot, session, turn_info, status_bar,
                          history_md, selected_pair_dd, score_row, save_status]

        def on_preset_change(name):
            is_auto = (PRESETS.get(name) is None)
            if is_auto:
                sess = new_session(auto_scene=True)
                return (
                    gr.update(value="（自动）", interactive=False),
                    gr.update(value="（自动）", interactive=False),
                    gr.update(value="（自动）", interactive=False),
                    [], sess,
                    "*自动匹配模式 · 对话已重置，等待来电方发言 ...*",
                    "🟢 就绪 · 自动场景识别",
                    "*暂无对话历史*",
                    gr.update(
                        choices=_build_pair_choices((dict(DEFAULT_SCENE_POOL), list(DEFAULT_BURST_POOL))),
                        value="",
                    ),
                    gr.update(visible=False),
                    gr.update(visible=False, value=""),
                )
            s, t, r = PRESETS[name]
            sess = new_session(s or "生活", t or "无", r or "无", auto_scene=False)
            return (
                gr.update(value=s, interactive=True),
                gr.update(value=t, interactive=True),
                gr.update(value=r, interactive=True),
                [], sess,
                "*对话已重置，等待来电方发言 ...*",
                "🟢 就绪",
                "*暂无对话历史*",
                gr.update(
                    choices=_build_pair_choices((dict(DEFAULT_SCENE_POOL), list(DEFAULT_BURST_POOL)), session=sess),
                    value=_pair_option_value(t or "无", r or "无", s or "生活") if t and r else "",
                ),
                gr.update(visible=False),
                gr.update(visible=False, value=""),
            )

        preset_dd.change(
            fn=on_preset_change,
            inputs=[preset_dd],
            outputs=_reset_outputs,
        )

        # 2) 应用设置 / 重置对话
        def do_reset(s, t, r, dd_name):
            is_auto = (PRESETS.get(dd_name) is None)
            if is_auto:
                sess = new_session(auto_scene=True)
            else:
                sess = new_session(s or "生活", t or "无", r or "无", auto_scene=False)
            return ([], sess, "*对话已重置，等待来电方发言 ...*", "🟢 就绪",
                    "*暂无对话历史*",
                    _selected_pair_update(sess, (dict(DEFAULT_SCENE_POOL), list(DEFAULT_BURST_POOL))),
                    gr.update(visible=False),
                    gr.update(visible=False, value=""))

        _reset_outputs_no_tb = [chatbot, session, turn_info, status_bar,
                                history_md, selected_pair_dd, score_row, save_status]

        def do_apply(s, t, r, dd_name, reg_df, bst_df):
            new_regular = on_regular_edit(reg_df)
            new_burst = on_burst_edit(bst_df)
            is_auto = (PRESETS.get(dd_name) is None)
            if is_auto:
                sess = new_session(auto_scene=True)
            else:
                sess = new_session(s or "生活", t or "无", r or "无", auto_scene=False)
            pool = (new_regular, new_burst)
            return ([], sess, "*对话已重置，等待来电方发言 ...*", "🟢 就绪",
                    "*暂无对话历史*",
                    _selected_pair_update(sess, pool),
                    gr.update(visible=False),
                    gr.update(visible=False, value=""), pool)

        apply_btn.click(
            fn=do_apply,
            inputs=[scene_tb, trigger_tb, target_tb, preset_dd,
                    regular_df, burst_df],
            outputs=_reset_outputs_no_tb + [pool_state],
        )
        reset_btn.click(
            fn=do_reset,
            inputs=[scene_tb, trigger_tb, target_tb, preset_dd],
            outputs=_reset_outputs_no_tb,
        )

        # 3) 场景预设池编辑
        def on_regular_edit(df):
            rows = df.values.tolist() if hasattr(df, "values") else df
            return _regular_pool_from_rows(rows)

        def on_burst_edit(df):
            rows = df.values.tolist() if hasattr(df, "values") else df
            return _burst_pool_from_rows(rows)

        regular_df.change(
            fn=lambda df, ps: (on_regular_edit(df), ps[1]),
            inputs=[regular_df, pool_state],
            outputs=[pool_state],
        )
        burst_df.change(
            fn=lambda df, ps: (ps[0], on_burst_edit(df)),
            inputs=[burst_df, pool_state],
            outputs=[pool_state],
        )

        def on_burst_add(df):
            rows = df.values.tolist() if hasattr(df, "values") else list(df)
            rows.append(["", ""])
            return rows

        burst_add_btn.click(
            fn=on_burst_add,
            inputs=[burst_df],
            outputs=[burst_df],
        )

        def on_pool_restore():
            return (
                DEFAULT_POOL_DATA,
                DEFAULT_BURST_DATA,
                (dict(DEFAULT_SCENE_POOL), list(DEFAULT_BURST_POOL)),
            )

        pool_restore_btn.click(
            fn=on_pool_restore,
            outputs=[regular_df, burst_df, pool_state],
        )

        # 4) 发送消息
        def on_send(msg, sess, pool_tuple):
            if not msg or not msg.strip():
                return (
                    conv_to_chatbot(sess.get("conversation", [])),
                    sess, "", _status_text(sess), msg,
                    _build_history_html(sess),
                    _selected_pair_update(sess, pool_tuple),
                    gr.update(), gr.update(),
                )
            regular_pool, burst_pool = pool_tuple
            # 首轮在执行 process_turn 的同时，异步并行启动突发预设池预处理
            if (
                burst_preprocessor is not None
                and sess.get("turn_count", 0) == 0
                and burst_pool
            ):
                burst_preprocessor.start(burst_pool)
            ch, sess, inf, st = process_turn(msg.strip(), sess, regular_pool, burst_pool)
            return _after_turn(sess, ch, inf, st, pool_tuple)

        send_btn.click(
            fn=on_send,
            inputs=[msg_tb, session, pool_state],
            outputs=_send_outputs,
        )
        msg_tb.submit(
            fn=on_send,
            inputs=[msg_tb, session, pool_state],
            outputs=_send_outputs,
        )

        # 5) 模拟无应答
        def on_no_resp(sess, pool_tuple):
            regular_pool, burst_pool = pool_tuple
            if (
                burst_preprocessor is not None
                and sess.get("turn_count", 0) == 0
                and burst_pool
            ):
                burst_preprocessor.start(burst_pool)
            ch, sess, inf, st = process_turn("(长时间没有应答)", sess, regular_pool, burst_pool)
            return _after_turn(sess, ch, inf, st, pool_tuple)

        no_resp_btn.click(
            fn=on_no_resp,
            inputs=[session, pool_state],
            outputs=_send_outputs,
        )

        # 6) 用户挂断
        def on_user_hangup(sess, pool_tuple):
            if sess.get("ended"):
                return (
                    conv_to_chatbot(sess.get("conversation", [])),
                    sess, "⚠️ 对话已结束", _status_text(sess), gr.update(),
                    _build_history_html(sess),
                    _selected_pair_update(sess, pool_tuple),
                    gr.update(visible=True), gr.update(visible=False, value=""),
                )
            sess["ended"] = True
            conv = sess.get("conversation", [])
            return (
                conv_to_chatbot(conv), sess,
                "### ☎️ 用户主动挂断\n请在上方打分后点击「保存结果」。",
                _status_text(sess), gr.update(),
                _build_history_html(sess),
                _selected_pair_update(sess, pool_tuple),
                gr.update(visible=True),
                gr.update(visible=False, value=""),
            )

        hangup_btn.click(
            fn=on_user_hangup,
            inputs=[session, pool_state],
            outputs=_send_outputs,
        )

        # 7) 保存结果
        def on_save(dialogue_satisfaction, target_completed, sess, pool_tuple, uname, selected_pair):
            if not uname or not uname.strip():
                return sess, gr.update(visible=True, value="⚠️ 请先在顶部「对话人」栏填写你的名字，再保存。")
            if sess.get("saved"):
                return sess, gr.update(visible=True, value="⚠️ 本条对话已保存，无需重复操作。")
            history = sess.get("turn_history", [])
            if not history:
                return sess, gr.update(visible=True, value="⚠️ 无对话记录，无法保存。")
            if target_completed not in {"是", "否", "本次无目标"}:
                return sess, gr.update(visible=True, value="⚠️ 请选择「目标是否完成」。")
            selected_query, selected_answer, _ = _parse_pair_selection(selected_pair)
            if target_completed in {"是", "否"} and (not selected_query or not selected_answer):
                return sess, gr.update(
                    visible=True,
                    value="⚠️ 目标选择「是」或「否」时，必须选择一个测试 pair。",
                )
            regular_pool, _ = pool_tuple
            record = _build_save_record(
                sess,
                float(dialogue_satisfaction),
                target_completed,
                regular_pool,
                user_name=uname.strip(),
                selected_pair=selected_pair,
            )
            with open(SAVE_PATH, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
            sess["saved"] = True
            return sess, gr.update(
                visible=True,
                value=(
                    f"✅ 已保存到 `{os.path.basename(SAVE_PATH)}`"
                    f"（满意度 {record['dialogue_satisfaction']}，目标完成：{record['target_completed']}，"
                    f"共 {record['total_turns']} 轮）"
                ),
            )

        save_btn.click(
            fn=on_save,
            inputs=[
                satisfaction_radio,
                target_completed_radio,
                session,
                pool_state,
                user_name_tb,
                selected_pair_dd,
            ],
            outputs=[session, save_status],
        )

    return app


# ═══════════════════════════════════════════════════
#  入口
# ═══════════════════════════════════════════════════
def main():
    ap = argparse.ArgumentParser(description="通话助理交互式 Web Demo")
    ap.add_argument("--host", type=str, default="127.0.0.1",
                    help="监听地址，默认仅本机 127.0.0.1；如需局域网访问可自行改为 0.0.0.0")
    ap.add_argument("--port", type=int, default=7860, help="服务端口 (默认 7860)")
    ap.add_argument("--root-path", type=str, default="", help="反代路径前缀，例如 /proxy/7860")
    args = ap.parse_args()

    try:
        init_resources()
    except Exception as e:
        print(f"\n⚠️ 资源初始化失败: {e}")
        print("  Demo 仍然会启动，但发送消息时会报错。\n")

    app = build_app()
    app.launch(
        server_name=args.host,
        server_port=args.port,
        inbrowser=True,
        theme=gr.themes.Soft(),
        css=CUSTOM_CSS,
        root_path=(args.root_path or None),
    )


if __name__ == "__main__":
    main()
