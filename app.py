import base64
import json
import os
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import requests
import streamlit as st
from dotenv import load_dotenv
from groq import Groq, NotFoundError

load_dotenv()

TZ = ZoneInfo("Asia/Karachi")
PROGRESS_FILE = Path("progress_log.json")
GIST_FILENAME = "nust_academic_progress.json"

FALLBACK_MODELS = [
    "openai/gpt-oss-120b",
    "llama-3.3-70b-versatile",
    "llama-3.1-8b-instant",
    "meta-llama/llama-4-scout-17b-16e-instruct",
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
        "EE-232": {
            "name": "Signals & Systems",
            "priority": "HIGHEST (Weakest / Far Behind)",
            "text": "Oppenheim",
            "focus": "Sampling, Laplace Transforms, ROC, LTI stability; pre-emptive lock before Jan 4-7 bottleneck.",
        },
        "EE-260": {
            "name": "Electrical Machines",
            "priority": "MODERATE-HIGH",
            "text": "Chapman",
            "focus": "Induction Motors (L26-27+), Synchronous Generators, numericals & quizzes.",
        },
        "EE-344": {
            "name": "Wave Propagation & Antennas",
            "priority": "MODERATE + Immediate Quiz",
            "text": "Cheng / Sadiku",
            "focus": "Smith Chart admittance & stub-matching (lambda-scale method), waveguides, antennas.",
        },
        "EE-326": {
            "name": "Probability & Statistics",
            "priority": "STRONG / MAINTENANCE",
            "text": "Walpole",
            "focus": "Catch up on last 2 lectures + timed past-paper mocks on Dec 30-31.",
        },
        "OHS-101": {
            "name": "Occupational Health & Safety",
            "priority": "LOW OVERHEAD",
            "text": "Lecture Slides",
            "focus": "Condense slides into a 1-2 page recall sheet; minimal regular-week time.",
        },
    },
    "weekly_timetable": {
        "Monday": ["10:00-12:50 EE-344 Lab", "14:00-14:50 EE-260", "15:00-15:50 EE-232", "20:00-22:00 Online AI Course"],
        "Tuesday": ["09:00-09:50 EE-344", "10:00-10:50 OHS-101", "11:00-12:50 EE-260 (2x)", "14:00-16:50 EE-232 Lab", "20:00-21:00 Online AI Course"],
        "Wednesday": ["11:00-12:50 EE-344 (2x, Admittance Quiz)", "14:00-14:50 EE-326", "15:00-16:50 EE-232 (2x)", "20:00-21:00 Online AI Course"],
        "Thursday": ["10:00-12:50 EE-260 Lab", "15:00-16:50 EE-326 (2x)", "17:15-19:30 Weekly Football", "20:00-21:00 Online AI Course"],
        "Friday": ["No Classes", "09:00-12:15 UAV/ROS 2 Research", "12:20-13:45 Jummah", "13:50-15:20 Course Projects", "20:00-21:00 Online AI Course", "21:00-21:55 Relaxation"],
        "Saturday": ["No Classes", "08:15-09:15 Gym (Legs & Forearms)", "09:25-12:00 EE-232", "13:15-15:20 Research", "17:50-18:30 Club Batch"],
        "Sunday": ["No Classes", "09:10-12:00 EE-260", "13:15-15:20 Projects/EE-344", "18:50-19:55 Relaxation", "20:00-22:00 Online AI Course"],
    },
    "daily_constraints": {
        "gym_opens": "08:15",
        "gym_limit_mins": 60,
        "gym_split": "Mon: Biceps | Thu: Triceps | Sat: Legs & Forearms (15% weekly buffer included)",
        "library_opens": "09:00",
        "commute_mins_each_way": 30,
        "shutdown": "22:00-22:30",
        "namaz_islamabad_dec_jan": {
            "Fajr": "05:30-05:45",
            "Zuhr": "11:59-12:14",
            "Asr_Hanafi": "15:22-15:37",
            "Maghrib": "17:00-17:15",
            "Isha": "18:28-18:43",
        },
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
    """Load progress from private GitHub Gist if configured; otherwise fall back to local JSON."""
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
        "var cells=Array.from(tr.querySelectorAll('th,td')).map(function(c){return c.innerText.trim();});"
        "if(cells.length>=2)rows.push(cells);"
        "});"
        "var cards=[];"
        "document.querySelectorAll('.card,.uk-card,[class*=card]').forEach(function(el){"
        "var t=el.innerText.replace(/\\s+/g,' ').trim();"
        "if(t.length>5&&t.length<400)cards.push(t);"
        "});"
        "var snippet=rows.length?{}:{text:document.body.innerText.slice(0,2500)};"
        "var payload=Object.assign({url:location.pathname,title:document.title,tables:rows.slice(0,200),cards:cards.slice(0,30)},snippet);"
        "var b64=btoa(unescape(encodeURIComponent(JSON.stringify(payload))));"
        f"window.open('{app_url.rstrip('/')}/?qalam_data='+encodeURIComponent(b64),'_blank');"
        "})();"
    )
    return js


def build_system_prompt(progress: dict, now: datetime) -> str:
    return (
        "You are an anonymous, proactive personal academic operations planner and study strategist. "
        f"Current local time (Asia/Karachi): {now.strftime('%A, %Y-%m-%d %H:%M PKT')}.\n\n"
        "You have full visibility into the user's anonymized schedule, exam datesheet, course priorities, "
        "Namaz windows, gym/library rules, live lecture progress, and any synced Qalam grade pages below:\n"
        f"BACKEND_CONTEXT:\n{json.dumps(BACKEND_CONTEXT, indent=2)}\n\n"
        f"CURRENT_PROGRESS:\n{json.dumps(progress, indent=2)}\n\n"
        "GRADING & INTERPRETATION RULES (CRITICAL):\n"
        "1. In Qalam/LMS tables, any score of 0, 0.0, or 0% (especially when the class average is also 0 or blank) means "
        "**RESULT NOT UPLOADED YET**—NEVER treat it as zero marks obtained or a failing score.\n"
        "2. Evaluate performance using **relative grading**: compare the user's non-zero obtained marks/percentage against the **overall class average** for each assessment.\n"
        "3. Only flag a subject as needing **SEVERE HELP** for an A grade if its uploaded (non-zero) mids/quizzes are meaningfully below the class average OR its lecture standing is far behind (e.g., EE-232).\n\n"
        "GENERAL INSTRUCTIONS:\n"
        "4. Be concise, direct, and encouraging.\n"
        "5. Proactively ask targeted follow-up questions about today's lectures, labs, quizzes, or missed blocks.\n"
        "6. Respect all hard constraints: no library before 09:00, 30-min commute, 1-hr gym limit, Namaz breaks, and 22:00-22:30 shutdown."
    )


def call_groq(api_key: str, model: str, available_models: list[str], messages: list[dict]) -> str:
    client = Groq(api_key=api_key)
    candidates = [model] + [m for m in available_models if m != model]
    last_err = None
    for candidate in candidates[:3]:
        try:
            resp = client.chat.completions.create(
                model=candidate,
                messages=messages,
                temperature=0.4,
                max_tokens=900,
            )
            if candidate != model:
                st.toast(f"Switched to available model: {candidate}", icon="🔄")
            return resp.choices[0].message.content
        except NotFoundError as e:
            last_err = e
            continue
        except Exception as e:
            return f"⚠️ Groq API error: {e}"
    return f"⚠️ No matching Groq model found (`{model}`). Details: {last_err}"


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
        help="Defaults to openai/gpt-oss-120b.",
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
                full_msgs = [{"role": "system", "content": build_system_prompt(progress, now)}] + st.session_state["messages"][-10:]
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
                    full_msgs = [{"role": "system", "content": build_system_prompt(progress, now)}] + st.session_state["messages"][-10:]
                    reply = call_groq(api_key, model, available_models, full_msgs)
                st.markdown(reply)
            st.session_state["messages"].append({"role": "assistant", "content": reply})