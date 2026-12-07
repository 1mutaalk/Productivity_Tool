import base64
import json
import os
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import requests
import streamlit as st
from dotenv import load_dotenv
from groq import APIStatusError, Groq, NotFoundError, RateLimitError

load_dotenv()

TZ = ZoneInfo("Asia/Karachi")
PROGRESS_FILE = Path("progress_log.json")
GIST_FILENAME = "nust_academic_progress.json"

FALLBACK_MODELS = [
    "openai/gpt-oss-120b",
    "llama-3.3-70b-versatile",
    "meta-llama/llama-4-scout-17b-16e-instruct",
    "llama-3.1-8b-instant",
    "qwen/qwen3-32b",
    "openai/gpt-oss-20b",
]

# Anonymized backend context (no personal identifiers)
BACKEND_CONTEXT = {
    "academic_profile": {
        "program": "5th Semester Electrical Engineering (Section D)",
        "campus": "H-12 Campus, Islamabad",
        "classes_end": "2026-12-29",
    },
    "exam_datesheet": [
        {"date": "2027-01-01", "time": "09:30-12:30", "course": "EE-326 Probability & Statistics"},
        {"date": "2027-01-04", "time": "13:30-16:30", "course": "EE-344 Wave Propagation & Antennas"},
        {"date": "2027-01-05", "time": "09:30-12:30", "course": "OHS-101 Occupational Health & Safety"},
        {"date": "2027-01-06", "time": "09:30-12:30", "course": "EE-232 Signals & Systems"},
        {"date": "2027-01-07", "time": "13:30-16:30", "course": "EE-260 Electrical Machines"},
    ],
    "course_priorities": {
        "EE-232": {"name": "Signals & Systems", "priority": "HIGHEST (Weakest)", "text": "Oppenheim"},
        "EE-260": {"name": "Electrical Machines", "priority": "MODERATE-HIGH", "text": "Chapman"},
        "EE-344": {"name": "Wave Propagation & Antennas", "priority": "MODERATE + Wed Quiz", "text": "Cheng/Sadiku"},
        "EE-326": {"name": "Probability & Statistics", "priority": "STRONG / MAINTENANCE", "text": "Walpole"},
        "OHS-101": {"name": "Occupational Health & Safety", "priority": "LOW OVERHEAD", "text": "Slides"},
    },
    "weekly_timetable": {
        "Monday": ["10:00-12:50 EE-344 Lab", "14:00 EE-260", "15:00 EE-232", "20:00-22:00 AI Course"],
        "Tuesday": ["09:00 EE-344", "10:00 OHS-101", "11:00-12:50 EE-260", "14:00-16:50 EE-232 Lab", "20:00-21:00 AI Course"],
        "Wednesday": ["11:00-12:50 EE-344 (Quiz)", "14:00 EE-326", "15:00-16:50 EE-232", "20:00-21:00 AI Course"],
        "Thursday": ["10:00-12:50 EE-260 Lab", "15:00-16:50 EE-326", "17:15-19:30 Football", "20:00-21:00 AI Course"],
        "Friday": ["No Classes", "09:00-12:15 Research", "12:20-13:45 Jummah", "13:50-15:20 Projects", "20:00-21:00 AI Course"],
        "Saturday": ["No Classes", "08:15-09:15 Gym(Legs)", "09:25-12:00 EE-232", "13:15-15:20 Research", "17:50 Club"],
        "Sunday": ["No Classes", "09:10-12:00 EE-260", "13:15-15:20 Projects/EE-344", "20:00-22:00 AI Course"],
    },
    "daily_constraints": {
        "gym": "Opens 08:15, 60m max (Mon:Biceps, Thu:Triceps, Sat:Legs+Forearms)",
        "library_opens": "09:00",
        "commute_each_way": "30m",
        "shutdown": "22:00-22:30",
        "namaz_dec_jan": "Fajr 05:30-05:45 | Zuhr 11:59-12:14 | Asr 15:22-15:37 | Maghrib 17:00-17:15 | Isha 18:28-18:43",
    },
}

DEFAULT_PROGRESS = {
    "courses": {
        "EE-232": {"lectures_done": 18, "lectures_total": 32, "notes": "Working through Oppenheim Sampling & Laplace."},
        "EE-260": {"lectures_done": 25, "lectures_total": 32, "notes": "On Induction Motors (L26-27+)."},
        "EE-344": {"lectures_done": 24, "lectures_total": 30, "notes": "2 admittance examples done; quiz on Wed."},
        "EE-326": {"lectures_done": 28, "lectures_total": 30, "notes": "Only last 2 lectures remaining."},
        "OHS-101": {"lectures_done": 20, "lectures_total": 24, "notes": "Need 1-2 page recall sheet."},
    },
    "synced_qalam_pages": {},
    "daily_checkins": [],
}


def get_secret(name: str) -> str:
    val = os.getenv(name, "").strip()
    if val:
        return val
    try:
        s_val = st.secrets.get(name, "").strip()
        if s_val:
            return s_val
    except Exception:
        pass
    return ""


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_available_models(api_key: str) -> list[str]:
    try:
        client = Groq(api_key=api_key)
        models = client.models.list().data
        excluded = ("whisper", "guard", "tts", "orpheus", "playai")
        chat_ids = [
            m.id for m in models
            if m.id and not any(tok in m.id.lower() for tok in excluded)
        ]
        preferred = [m for m in FALLBACK_MODELS if m in chat_ids]
        others = sorted([m for m in chat_ids if m not in preferred])
        return preferred + others if (preferred or others) else FALLBACK_MODELS
    except Exception:
        return FALLBACK_MODELS


def load_progress() -> tuple[dict, str]:
    gh_token = get_secret("GITHUB_TOKEN")
    gist_id = get_secret("GIST_ID")

    if gh_token and gist_id:
        try:
            r = requests.get(
                f"https://api.github.com/gists/{gist_id}",
                headers={"Authorization": f"Bearer {gh_token}", "Accept": "application/vnd.github+json"},
                timeout=8,
            )
            if r.ok:
                files = r.json().get("files", {})
                if GIST_FILENAME in files and files[GIST_FILENAME].get("content"):
                    data = json.loads(files[GIST_FILENAME]["content"])
                    data.setdefault("synced_qalam_pages", {})
                    return data, "☁️ GitHub Gist (Cloud Synced)"
        except Exception:
            pass

    if PROGRESS_FILE.exists():
        try:
            data = json.loads(PROGRESS_FILE.read_text(encoding="utf-8"))
            data.setdefault("synced_qalam_pages", {})
            return data, "⚠️ Local Ephemeral Storage"
        except json.JSONDecodeError:
            pass
    return json.loads(json.dumps(DEFAULT_PROGRESS)), "⚠️ Local Ephemeral Storage"


def save_progress(data: dict) -> None:
    payload = json.dumps(data, indent=2)
    PROGRESS_FILE.write_text(payload, encoding="utf-8")

    gh_token = get_secret("GITHUB_TOKEN")
    gist_id = get_secret("GIST_ID")
    if gh_token and gist_id:
        try:
            requests.patch(
                f"https://api.github.com/gists/{gist_id}",
                headers={"Authorization": f"Bearer {gh_token}", "Accept": "application/vnd.github+json"},
                json={"files": {GIST_FILENAME: {"content": payload}}},
                timeout=8,
            )
        except Exception as e:
            st.toast(f"Cloud save warning: {e}", icon="⚠️")


def build_bookmarklet(app_url: str) -> str:
    js = (
        "javascript:(function(){"
        "var rows=[];"
        "document.querySelectorAll('table tr').forEach(function(tr){"
        "var cells=Array.from(tr.querySelectorAll('th,td')).map(function(c){return c.innerText.replace(/\\s+/g,' ').trim();});"
        "if(cells.length>=2)rows.push(cells);"
        "});"
        "var cards=[];"
        "document.querySelectorAll('.card,.uk-card,[class*=card]').forEach(function(el){"
        "var t=el.innerText.replace(/\\s+/g,' ').trim();"
        "if(t.length>5&&t.length<300)cards.push(t);"
        "});"
        "var snippet=rows.length?{}:{text:document.body.innerText.slice(0,1800)};"
        "var payload=Object.assign({url:location.pathname,title:document.title,tables:rows.slice(0,120),cards:cards.slice(0,20)},snippet);"
        "var b64=btoa(unescape(encodeURIComponent(JSON.stringify(payload))));"
        f"window.open('{app_url.rstrip('/')}/?qalam_data='+encodeURIComponent(b64),'_blank');"
        "})();"
    )
    return js


def compact_qalam_summary(synced_pages: dict) -> str:
    """Compress synced Qalam tables into compact pipe-separated lines to stay well under Groq's 8K TPM limit."""
    if not synced_pages:
        return "None synced yet."
    out = []
    for p_key, p_val in synced_pages.items():
        data = p_val.get("data", {})
        title = data.get("title") or p_key
        out.append(f"[{title} ({p_key})]")
        for row in data.get("tables", [])[:60]:
            cleaned = [str(c).replace("\n", " ").strip() for c in row if str(c).strip()]
            if cleaned:
                out.append(" | ".join(cleaned))
        if not data.get("tables") and data.get("cards"):
            out.extend(data["cards"][:10])
    return "\n".join(out)[:5500]


def build_system_prompt(progress: dict, now: datetime) -> str:
    compact_ctx = json.dumps(BACKEND_CONTEXT, separators=(",", ":"))
    compact_courses = json.dumps(progress.get("courses", {}), separators=(",", ":"))
    compact_checkins = json.dumps(progress.get("daily_checkins", [])[-5:], separators=(",", ":"))
    qalam_txt = compact_qalam_summary(progress.get("synced_qalam_pages", {}))

    return (
        "You are an anonymous, proactive personal academic operations planner and study strategist. "
        f"Local time (Asia/Karachi): {now.strftime('%a %Y-%m-%d %H:%M PKT')}.\n"
        f"CONTEXT:{compact_ctx}\n"
        f"LECTURES:{compact_courses}\n"
        f"RECENT_CHECKINS:{compact_checkins}\n"
        f"QALAM_GRADES:\n{qalam_txt}\n\n"
        "GRADING RULES:\n"
        "1. Any score of 0, 0.0, or 0% (especially if class avg is 0/blank) means RESULT NOT UPLOADED YET—never treat it as 0 marks.\n"
        "2. Use relative grading: compare uploaded (non-zero) marks against the overall class average.\n"
        "3. Flag SEVERE HELP only when uploaded marks are meaningfully below class avg or lectures are far behind (EE-232).\n"
        "4. Be concise, respect all gym/library/Namaz/shutdown constraints, and ask 1-2 targeted follow-up questions."
    )


def call_groq(api_key: str, model: str, available_models: list[str], messages: list[dict]) -> str:
    client = Groq(api_key=api_key)
    candidates = [model] + [
        m for m in ["llama-3.3-70b-versatile", "meta-llama/llama-4-scout-17b-16e-instruct", "llama-3.1-8b-instant"]
        if m != model and m in available_models
    ]
    last_err = None
    for candidate in candidates:
        try:
            resp = client.chat.completions.create(
                model=candidate,
                messages=messages,
                temperature=0.4,
                max_tokens=900,
            )
            if candidate != model:
                st.toast(f"Token limit reached on {model}; switched to {candidate}", icon="🔄")
            return resp.choices[0].message.content
        except (NotFoundError, RateLimitError) as e:
            last_err = e
            continue
        except APIStatusError as e:
            if e.status_code == 413:
                last_err = e
                continue
            return f"⚠️ Groq API error: {e}"
        except Exception as e:
            return f"⚠️ Groq API error: {e}"
    return f"⚠️ Groq rate/token limit reached across models. Details: {last_err}"


st.set_page_config(page_title="Academic Ops & Study Strategist", page_icon="📚", layout="wide")
st.title("📚 Daily Academic Ops & Study Strategist")

now = datetime.now(TZ)
progress, storage_status = load_progress()

if "qalam_data" in st.query_params:
    try:
        raw_b64 = st.query_params["qalam_data"]
        decoded = json.loads(base64.b64decode(raw_b64).decode("utf-8"))
        page_key = decoded.get("url") or decoded.get("title") or "qalam_page"
        progress["synced_qalam_pages"][page_key] = {
            "synced_at": now.isoformat(timespec="minutes"),
            "data": decoded,
        }
        save_progress(progress)
        st.query_params.clear()
        st.toast(f"Synced Qalam page: {page_key}", icon="🚀")
        st.session_state["pending_prompt"] = (
            f"I just synced my Qalam page ({page_key}). Compare my uploaded (non-zero) mids/quizzes against the overall class average "
            "(treating any 0 or 0% as not uploaded yet), tell me which subjects need SEVERE help for an A grade, and adjust my study priorities."
        )
    except Exception as e:
        st.warning(f"Could not decode Qalam sync payload: {e}")

with st.sidebar:
    st.header("⚙️ Configuration")
    stored_key = get_secret("GROQ_API_KEY")
    api_key = stored_key or st.text_input("Groq API Key", type="password", placeholder="gsk_...")
    available_models = fetch_available_models(api_key) if api_key else FALLBACK_MODELS
    default_idx = available_models.index("openai/gpt-oss-120b") if "openai/gpt-oss-120b" in available_models else 0
    model = st.selectbox(
        "Free Groq Model",
        options=available_models,
        index=default_idx,
        help="Defaults to openai/gpt-oss-120b (auto-falls back to higher-TPM models if a 413/429 occurs).",
    )
    st.caption(f"Storage: {storage_status}")
    if "Local" in storage_status:
        with st.expander("☁️ Enable Permanent Cloud Storage"):
            st.markdown(
                "Add `GITHUB_TOKEN` (classic token with `gist` scope) and `GIST_ID` (from a secret Gist at `gist.github.com` containing `{}`) "
                "to **Manage app → Settings → Secrets**."
            )
    st.caption(f"Local Time: {now.strftime('%a %d %b %Y, %H:%M PKT')}")

    st.divider()
    st.subheader("📅 Today's Fixed Anchors")
    today_name = now.strftime("%A")
    for item in BACKEND_CONTEXT["weekly_timetable"].get(today_name, []):
        st.markdown(f"- {item}")

col_left, col_right = st.columns([1.05, 1.35], gap="large")

with col_left:
    tab_lectures, tab_sync, tab_checkin = st.tabs(["📈 Lectures", "⚡ 1-Click Qalam Sync", "📝 Check-In"])

    with tab_lectures:
        updated = False
        for code, info in progress["courses"].items():
            meta = BACKEND_CONTEXT["course_priorities"][code]
            with st.expander(f"{code} — {meta['name']} ({meta['priority']})", expanded=(code == "EE-232")):
                done = st.number_input(
                    f"{code} Lectures Covered",
                    min_value=0,
                    max_value=info["lectures_total"],
                    value=info["lectures_done"],
                    key=f"lec_{code}",
                )
                notes = st.text_input(f"{code} Current Topic / Blocker", value=info["notes"], key=f"note_{code}")
                if done != info["lectures_done"] or notes != info["notes"]:
                    progress["courses"][code]["lectures_done"] = int(done)
                    progress["courses"][code]["notes"] = notes
                    updated = True
                st.progress(done / max(info["lectures_total"], 1))
        if updated:
            save_progress(progress)
            st.toast("Lecture progress saved!", icon="✅")

    with tab_sync:
        st.markdown("**Zero-Manual-Entry Qalam Sync (Bookmarklet)**")
        st.caption("Open each Qalam course's **Results / Gradebook** page (where Mids & Quizzes are shown) and click `Sync Qalam`.")
        app_url = st.text_input("Your Streamlit App URL", value="https://your-app-name.streamlit.app")
        st.code(build_bookmarklet(app_url), language="text")

        st.divider()
        synced_pages = progress.get("synced_qalam_pages", {})
        if synced_pages:
            st.success(f"Synced {len(synced_pages)} Qalam page(s)")
            for p_key, p_val in synced_pages.items():
                with st.expander(f"{p_key} (synced {p_val.get('synced_at', '')})"):
                    st.json(p_val.get("data", {}))
            if st.button("🚨 Diagnose All Synced Grades for A-Grade Risk", use_container_width=True):
                st.session_state["pending_prompt"] = (
                    "Analyze all my synced Qalam pages. Compare my non-zero uploaded marks against the overall class average "
                    "(treat any 0 or 0% as result not uploaded yet), flag which subjects need SEVERE help for an A grade, and update my study focus."
                )
        else:
            st.info("No Qalam data synced yet. Open a Qalam Results/Gradebook page and click `Sync Qalam`.")

    with tab_checkin:
        with st.form("checkin_form", clear_on_submit=True):
            mood = st.select_slider("Energy / Focus Today", options=["Low", "Moderate", "High"], value="Moderate")
            completed = st.text_area("What did you finish today (lectures, labs, gym, research)?")
            blocker = st.text_input("Anything missed or blocking you?")
            submitted = st.form_submit_button("Log & Ask Strategist")

        if submitted and (completed or blocker):
            entry = {
                "timestamp": now.isoformat(timespec="minutes"),
                "energy": mood,
                "completed": completed,
                "blocker": blocker,
            }
            progress["daily_checkins"].append(entry)
            progress["daily_checkins"] = progress["daily_checkins"][-14:]
            save_progress(progress)
            st.session_state["pending_prompt"] = (
                f"Daily check-in logged ({now.strftime('%a %H:%M')}): Energy={mood}. "
                f"Completed: {completed or 'None noted'}. Blocker: {blocker or 'None'}. "
                "Review my progress, adjust my next study block if needed, and ask me 1-2 specific follow-up questions."
            )

with col_right:
    st.subheader("🤖 Proactive Groq Strategist")

    if "messages" not in st.session_state:
        st.session_state["messages"] = []

    if not api_key:
        st.info("Add your free `GROQ_API_KEY` in Streamlit Cloud Secrets (recommended) or the sidebar to start.")
    else:
        if st.button("✨ Prompt Me on Today's Progress", use_container_width=True):
            st.session_state["pending_prompt"] = (
                f"It is {now.strftime('%A, %b %d at %H:%M PKT')}. Based on my timetable, upcoming quizzes/exams, "
                "lecture progress, and any synced Qalam grades, prompt me on what I should be working on right now."
            )

        if "pending_prompt" in st.session_state:
            user_msg = st.session_state.pop("pending_prompt")
            st.session_state["messages"].append({"role": "user", "content": user_msg})
            with st.spinner("Thinking with Groq..."):
                full_msgs = [{"role": "system", "content": build_system_prompt(progress, now)}] + st.session_state["messages"][-6:]
                reply = call_groq(api_key, model, available_models, full_msgs)
            st.session_state["messages"].append({"role": "assistant", "content": reply})

        for msg in st.session_state["messages"]:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

        if chat_input := st.chat_input("Reply with your lecture progress, quiz update, or schedule change..."):
            st.session_state["messages"].append({"role": "user", "content": chat_input})
            with st.chat_message("user"):
                st.markdown(chat_input)
            with st.chat_message("assistant"):
                with st.spinner("Thinking with Groq..."):
                    full_msgs = [{"role": "system", "content": build_system_prompt(progress, now)}] + st.session_state["messages"][-6:]
                    reply = call_groq(api_key, model, available_models, full_msgs)
                st.markdown(reply)
            st.session_state["messages"].append({"role": "assistant", "content": reply})