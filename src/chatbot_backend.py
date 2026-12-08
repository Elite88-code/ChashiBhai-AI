import json
import os
import re
import sys
import requests
from datetime import datetime, timedelta
from google import genai
from google.genai.errors import APIError

from src.satellite_backend_v2 import analyze_satellite

DISTRICT_ALIASES = {
    "dhaka": "dhaka",
    "ঢাকা": "dhaka",
    "gazipur": "gazipur",
    "গাজীপুর": "gazipur",
    "rajshahi": "rajshahi",
    "রাজশাহী": "rajshahi",
    "bogura": "bogura",
    "বগুড়া": "bogura",
    "bogra": "bogura",
    "rangpur": "rangpur",
    "রংপুর": "rangpur",
    "khulna": "khulna",
    "খুলনা": "khulna",
    "barishal": "barishal",
    "বরিশাল": "barishal",
    "sylhet": "sylhet",
    "সিলেট": "sylhet",
    "chattogram": "chattogram",
    "চট্টগ্রাম": "chattogram",
    "cumilla": "cumilla",
    "কুমিল্লা": "cumilla",
    "mymensingh": "mymensingh",
    "ময়মনসিংহ": "mymensingh",
}

DISTRICT_COORDS = {
    "dhaka": {"bn": "ঢাকা", "lat": 23.8103, "lon": 90.4125},
    "gazipur": {"bn": "গাজীপুর", "lat": 24.0023, "lon": 90.4260},
    "rajshahi": {"bn": "রাজশাহী", "lat": 24.3636, "lon": 88.6241},
    "bogura": {"bn": "বগুড়া", "lat": 24.8481, "lon": 89.3730},
    "rangpur": {"bn": "রংপুর", "lat": 25.7439, "lon": 89.2752},
    "khulna": {"bn": "খুলনা", "lat": 22.8456, "lon": 89.5403},
    "barishal": {"bn": "বরিশাল", "lat": 22.7010, "lon": 90.3535},
    "sylhet": {"bn": "সিলেট", "lat": 24.8949, "lon": 91.8687},
    "chattogram": {"bn": "চট্টগ্রাম", "lat": 22.3569, "lon": 91.7832},
    "coxsbazar": {"bn": "কক্সবাজার", "lat": 21.4272, "lon": 92.0058},
    "cumilla": {"bn": "কুমিল্লা", "lat": 23.4607, "lon": 91.1809},
    "mymensingh": {"bn": "ময়মনসিংহ", "lat": 24.7471, "lon": 90.4203},
    "pabna": {"bn": "পাবনা", "lat": 24.0044, "lon": 89.2444},
    "naogaon": {"bn": "নওগাঁ", "lat": 24.7936, "lon": 88.9318},
    "natore": {"bn": "নাটোর", "lat": 24.4204, "lon": 88.9813},
    "jessore": {"bn": "যশোর", "lat": 23.1664, "lon": 89.2081},
    "kushtia": {"bn": "কুষ্টিয়া", "lat": 23.9014, "lon": 89.1204},
    "feni": {"bn": "ফেনী", "lat": 23.0159, "lon": 91.3976},
    "noakhali": {"bn": "নোয়াখালী", "lat": 22.8698, "lon": 91.0996},
    "bandarban": {"bn": "বান্দরবান", "lat": 22.1953, "lon": 92.2184},
    "moulvibazar": {"bn": "মৌলভীবাজার", "lat": 24.4829, "lon": 91.7685},
}

SYSTEM_INSTRUCTION = (
    "You are a Bangladeshi farmer's assistant.If needed, use the provided soil and real-time weather context to give actionable, accurate advice in Bengali. "
    "Answer friendly, logically and concisely. Only provide information that is necessary for the farmer's question. "
    "Do not include extra details that are not needed. "
    "Use the current weather timestamp and date context accurately. আজকে-কে 'কাল' বলবেন না। "
    "If heavy rain or high humidity is detected, warn the farmer about specific crop risks "
)


def load_soil_data(path=None):
    if path is None:
        path = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, "data", "soil.json"))

    if not os.path.exists(path):
        raise FileNotFoundError(f"Local soil file not found: {path}")

    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def normalize_district(district_name):
    if not district_name:
        return None

    normalized = district_name.strip().lower()
    normalized = re.sub(r"[^\w\s]+", "", normalized)
    if normalized in DISTRICT_COORDS:
        return normalized

    for alias, canonical in DISTRICT_ALIASES.items():
        if alias in normalized:
            return canonical

    return None

WEATHER_CODE_DESCRIPTIONS = {
    0: "পরিষ্কার আকাশ",
    1: "প্রধানত পরিষ্কার",
    2: "আংশিক মেঘাচ্ছন্ন",
    3: "মেঘলা আকাশ",
    45: "কুয়াশা",
    48: "ঘন কুয়াশা",
    51: "হালকা বৃষ্টি",
    53: "মাঝারি বৃষ্টি",
    55: "প্রবল বৃষ্টি",
    56: "হালকা বরফ ঝরবে",
    57: "প্রবল বরফ ঝরবে",
    61: "মৃদু বৃষ্টি",
    63: "মাঝারি বৃষ্টি",
    65: "প্রবল বৃষ্টি",
    66: "হালকা বরফবৃষ্টি",
    67: "প্রবল বরফবৃষ্টি",
    71: "হালকা তুষার",
    73: "মাঝারি তুষার",
    75: "প্রবল তুষার",
    77: "বরফগোলা",
    80: "হালকা বৃষ্টিপাত",
    81: "মাঝারি বৃষ্টিপাত",
    82: "প্রবল বৃষ্টিপাত",
    85: "হালকা শিলাবৃষ্টি",
    86: "প্রবল শিলাবৃষ্টি",
    95: "ঝড়ো বাতাস ও বজ্র",
    96: "হালকা বজ্রসহ ঝড়",
    99: "প্রবল বজ্রসহ ঝড়",
}

def get_weather_description(weather_code):
    if weather_code is None:
        return "আবহাওয়া তথ্য প্রস্তুত"
    return WEATHER_CODE_DESCRIPTIONS.get(weather_code, f"কোড {weather_code}")


def find_best_hourly_index(current_time, hourly_times):
    if not current_time or not hourly_times:
        return None

    if current_time in hourly_times:
        return hourly_times.index(current_time)

    try:
        current_dt = datetime.fromisoformat(current_time)
    except ValueError:
        return None

    candidates = [
        current_dt.replace(minute=0, second=0, microsecond=0),
        (current_dt - timedelta(hours=1)).replace(minute=0, second=0, microsecond=0),
        (current_dt + timedelta(hours=1)).replace(minute=0, second=0, microsecond=0),
    ]

    for candidate in candidates:
        candidate_str = candidate.isoformat(timespec="minutes")
        if candidate_str in hourly_times:
            return hourly_times.index(candidate_str)

    return None


def get_soil_by_district(district_name, soil_db=None):
    if soil_db is None:
        try:
            soil_db = load_soil_data()
        except Exception:
            return None

    key = normalize_district(district_name)
    if not key:
        return None

    return soil_db.get(key)


def get_weather(district_name):
    district_key = normalize_district(district_name)
    if not district_key:
        raise ValueError(
            "জেলা শনাক্ত করা যাচ্ছেনা। অনুগ্রহ করে বাংলা বা ইংরেজিতে জেলা নাম দিন, যেমন: dhaka / ঢাকা"
        )

    district_info = DISTRICT_COORDS.get(district_key)
    if not district_info:
        raise ValueError(
            "দুঃখিত, ওই জেলার কোঅর্ডিনেট ডাটাবেজে পাওয়া যায়নি।"
        )

    url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": district_info["lat"],
        "longitude": district_info["lon"],
        "current_weather": True,
        "hourly": "temperature_2m,relativehumidity_2m,precipitation",
        "daily": "temperature_2m_max,temperature_2m_min,rain_sum,precipitation_probability_max",
        "forecast_days": 3,
        "timezone": "Asia/Dhaka",
    }

    try:
        response = requests.get(url, params=params, timeout=15)
        response.raise_for_status()
        data = response.json()
    except requests.exceptions.RequestException as exc:
        raise ConnectionError(f"আবহাওয়ার সার্ভার থেকে ডেটা আনা যাচ্ছেনা: {exc}")

    current_weather = data.get("current_weather", {})
    hourly = data.get("hourly", {})
    daily = data.get("daily", {})

    current_temp_c = current_weather.get("temperature")
    current_time = current_weather.get("time")
    weather_code = current_weather.get("weathercode")

    humidity = None
    rain_mm = None
    if current_time and hourly:
        hourly_times = hourly.get("time", [])
        index = find_best_hourly_index(current_time, hourly_times)
        if index is None and hourly_times:
            today_str = current_time.split("T")[0] if "T" in current_time else None
            if today_str:
                same_day_indices = [i for i, t in enumerate(hourly_times) if t.startswith(today_str)]
                if same_day_indices:
                    index = same_day_indices[-1]
            if index is None:
                index = len(hourly_times) - 1

        if index is not None:
            humidity = hourly.get("relativehumidity_2m", [None])[index]
            rain_mm = hourly.get("precipitation", [None])[index]

    weather_desc = get_weather_description(weather_code)

    forecast = []
    daily_times = daily.get("time", [])
    for i, date_str in enumerate(daily_times[:3]):
        forecast.append(
            {
                "date": date_str,
                "max_temp_c": daily.get("temperature_2m_max", [None])[i],
                "min_temp_c": daily.get("temperature_2m_min", [None])[i],
                "rain_mm": daily.get("rain_sum", [None])[i],
                "chance_of_rain": daily.get("precipitation_probability_max", [None])[i],
            }
        )

    return {
        "district": district_key,
        "district_bn": district_info["bn"],
        "current_time": current_time,
        "current_date": current_time.split("T")[0] if current_time and "T" in current_time else None,
        "weather_text": weather_desc,
        "current_temp_c": current_temp_c,
        "humidity": humidity,
        "rain_mm": rain_mm,
        "forecast": forecast,
    }



def extract_district_from_text(text):
    if not text:
        return None

    normalized = text.strip().lower()
    normalized = re.sub(r"[^\w\s]+", "", normalized)

    for alias, canonical in DISTRICT_ALIASES.items():
        if alias in normalized:
            return canonical

    for district in DISTRICT_COORDS:
        if district in normalized:
            return district

    return None


def build_prompt(user_query, weather_data=None, soil_info=None, satellite_info=None, scan_context="", garden_location=None, garden_description=None):
    soil_text = ""
    if soil_info:
        soil_text = (
            f"জেলার মাটি: {soil_info.get('soil_bn', soil_info.get('soil', 'জানানো হয়নি'))}\n"
            f"pH: {soil_info.get('pH','জানানো হয়নি')}, N: {soil_info.get('N','-')}, P: {soil_info.get('P','-')}, K: {soil_info.get('K','-')}\n"
            f"অর্গানিক ম্যাটার: {soil_info.get('organic_matter','-')}\n"
        )

    if satellite_info:
        satellite_text = (
            f"Health: {satellite_info['good_pct']:.1f}% good, {satellite_info['medium_pct']:.1f}% medium, {satellite_info['bad_pct']:.1f}% problem.\n"
            f"Water: {satellite_info['water_good_pct']:.1f}% adequate, {satellite_info['water_low_pct']:.1f}% low.\n"
            f"Vegetation: {satellite_info['dense_pct']:.1f}% dense, {satellite_info['medium_veg_pct']:.1f}% moderate, {satellite_info['sparse_pct']:.1f}% sparse.\n"
            f"Bare soil: {satellite_info['bare_soil_pct']:.1f}%.\n\n"
            f"Advice:\n{satellite_info['advice']}"
        )

    weather_text = ""
    if weather_data:
        weather_text = (
            f"আধুনিক আপডেট: {weather_data.get('current_time', 'নির্ধারিত নয়')}\n"
            f"আজকের তারিখ: {weather_data.get('current_date', 'নির্ধারিত নয়')}\n"
            f"জেলার আবহাওয়া: {weather_data['weather_text']}\n"
            f"বর্তমান তাপমাত্রা: {weather_data['current_temp_c']}°C\n"
            f"আর্দ্রতা: {weather_data['humidity']}%\n"
            f"বর্তমান বৃষ্টিপাত: {weather_data['rain_mm']} mm\n"
            "পরবর্তী ৩ দিনের পূর্বাভাস:\n"
        )

        

        for day in weather_data["forecast"]:
            weather_text += (
                f"  - {day['date']}: সর্বোচ্চ {day['max_temp_c']}°C, সর্বনিম্ন {day['min_temp_c']}°C, "
                f"বৃষ্টি {day['rain_mm']} mm, বৃষ্টির সম্ভাবনা {day['chance_of_rain']}%\n"
            )
    elif scan_context:
        weather_text = "Scan context included below."

    garden_text = ""
    if garden_location or garden_description:
        garden_text = "Garden Context:\n"
        if garden_location:
            garden_text += f"Location/District: {garden_location}\n"
        if garden_description:
            garden_text += f"Crop description / notes: {garden_description}\n"

    prompt = (
        "যদি নিচের তথ্য ব্যবহার কারির প্রশ্নের জন্য লাগে। তাহলে, নিচের তথ্য ব্যবহার করে বাংলায় কৃষি পরামর্শ দিন। আর যদি না লাগে তাহলে উত্তর এ উল্লেখ করা থেকে বিরত থাক। তথ্য:\n\n"
        f"{scan_context}\n"
        f"{garden_text}\n"
        f"User Query:\n{user_query}\n\n"
        f"Soil Context:\n{soil_text}\n"
        f"Satelite Collected Context For this Crop Field:\n{satellite_info}\n"
        f"Weather Context:\n{weather_text}\n"
        "এই আবহাওয়া তথ্য আজকের আপডেট হিসেবে ব্যবহার করুন এবং আজকে-কে 'কাল' বলার চেষ্টা করবেন না। উল্লেখ্য, যদি ভারি বৃষ্টি বা উচ্চ আর্দ্রতা দেখা দেয়, বিশেষ করে আলু ও ধানের মতো ফসলের ক্ষেত্রে ফলনের ঝুঁকি এবং রোগের সতর্কতা লিখুন।"
        "যদি কোনো ব্যবহারকারী সার নিয়ে প্রশ্ন করেন, তবে মাটির pH মানের ওপর ভিত্তি করে তোমাকে নিচের নির্দেশিকা অনুযায়ী সুনির্দিষ্ট পরামর্শ দিতে হবে:" 
        "১. অম্লীয় বা টক মাটি (pH ৬.০ এর কম হলে): - ব্যবহারকারীকে জানাও যে মাটি অম্লীয় হওয়ার কারণে গাছ নাইট্রোজেন, ফসফরাস ও পটাশিয়াম ঠিকমতো শোষণ করতে পারছে না। - প্রতিকার: প্রতি শতকে (১ শতাংশে) ১ থেকে ১.৫ কেজি ডলোচুন বা কৃষি চুন মাটির সাথে মিশিয়ে দিতে বলো। - বিশেষ সতর্কবার্তা: চুন দেওয়ার অন্তত ১৫ দিন পর অন্যান্য রাসায়নিক সার দিতে হবে—এই বিষয়টি অবশ্যই মনে করিয়ে দেবে।" 
        "২. নিরপেক্ষ বা আদর্শ মাটি (pH ৬.০ থেকে ৭.০ হলে): - ব্যবহারকারীকে জানাও যে তাদের মাটি একদম পারফেক্ট আছে এবং এই অবস্থায় গাছ মাটি থেকে সবচেয়ে বেশি পুষ্টি গ্রহণ করতে পারে। - প্রতিকার: বাড়তি চুন বা জিপসাম দেওয়ার কোনো প্রয়োজন নেই। ফসলের ধরণ অনুযায়ী সরকারি কৃষি সম্প্রসারণ অধিদপ্তর অনুমোদিত স্বাভাবিক সারের মাত্রা (ইউরিয়া, টিএসপি, এমওপি) ব্যবহার করতে বলো।" 
        "৩. ক্ষারীয় মাটি (pH ৭.৫ এর বেশি হলে): - ব্যবহারকারীকে জানাও যে মাটি ক্ষারীয় হলে গাছে আয়রন, দস্তা ও বোরনের অভাব দেখা দেয়। - প্রতিকার: প্রতি শতকে ১ থেকে ১.৫ কেজি জিপসাম বা মাটি ভেদে প্রয়োজনীয় পরিমাণ সালফার (গন্ধক) ব্যবহার করতে বলো। সেই সাথে বেশি করে জৈব সার বা গোবর সার দেওয়ার পরামর্শ দাও। - বিশেষ টিপস: ক্ষারত্ব কমানোর জন্য রাসায়নিক সারের ক্ষেত্রে ইউরিয়ার পরিবর্তে 'অ্যামোনিয়াম সালফেট' সার ব্যবহার করতে বলো।"
    )
    return prompt


DEFAULT_GEMINI_API_KEY = "YOUR_API_KEY"  # এখানে আপনার আসল Gemini API কী বসান


class ChatbotBackend:
    """Google Gemini chat backend for plant health assistance."""

    def __init__(self, api_key=DEFAULT_GEMINI_API_KEY, model_name="gemini-3.1-flash-lite"):
        self.api_key = api_key
        self.model_name = model_name
        self.client = None

        if self.is_ready():
            try:
                self.client = genai.Client(api_key=self.api_key)
            except Exception as exc:
                print(f"Failed to initialize Gemini client: {exc}", file=sys.stderr)
                self.client = None

    def is_ready(self):
        return bool(self.api_key)

    def get_system_prompt(self):
        return SYSTEM_INSTRUCTION

    def build_messages(self, prompt_text):
        return [
            {"role": "system", "content": self.get_system_prompt()},
            {"role": "user", "content": prompt_text},
        ]

    def _extract_text(self, response):
        if response is None:
            return None

        # Gemini chat response may return Candidate/content/parts structure.
        if hasattr(response, "candidates") and response.candidates:
            candidate = response.candidates[0]
            content = getattr(candidate, "content", None)
            if content is not None:
                parts = getattr(content, "parts", None)
                if isinstance(parts, list) and parts:
                    first_part = parts[0]
                    if hasattr(first_part, "text"):
                        text = getattr(first_part, "text")
                        if isinstance(text, str) and text.strip():
                            return text.strip()
                    if isinstance(first_part, dict):
                        text = first_part.get("text")
                        if isinstance(text, str) and text.strip():
                            return text.strip()

        if isinstance(response, dict):
            outputs = response.get("output") or response.get("outputs") or []
            if isinstance(outputs, list):
                text_parts = []
                for item in outputs:
                    if isinstance(item, dict):
                        content = item.get("content") or item.get("text")
                        if isinstance(content, list):
                            for piece in content:
                                if isinstance(piece, dict):
                                    text_parts.append(piece.get("text", ""))
                                elif isinstance(piece, str):
                                    text_parts.append(piece)
                        elif isinstance(content, str):
                            text_parts.append(content)
                return "\n".join([p for p in text_parts if p]).strip() or None

        if hasattr(response, "output"):
            outputs = getattr(response, "output")
            if isinstance(outputs, list):
                text_parts = []
                for item in outputs:
                    if hasattr(item, "content"):
                        contents = getattr(item, "content")
                        if isinstance(contents, list):
                            for piece in contents:
                                text_parts.append(getattr(piece, "text", str(piece)))
                        else:
                            text_parts.append(str(contents))
                    elif hasattr(item, "text"):
                        text_parts.append(getattr(item, "text", ""))
                return "\n".join([p for p in text_parts if p]).strip() or None

        if hasattr(response, "text"):
            return getattr(response, "text", "").strip() or None

        return None

    def send_message(self, user_message, scan_context="", garden_location=None, garden_description=None):
        if not self.is_ready() or self.client is None:
            return (
                "Gemini API key is not configured or the Gemini client is unavailable. "
                "Please set the hardcoded GEMINI API key in src/chatbot_backend.py and ensure the google-genai package is installed."
            )

        weather_data = None
        soil_info = None
        user_district = extract_district_from_text(user_message)
        garden_district = None
        if not user_district and garden_location:
            garden_district = extract_district_from_text(garden_location)

        if not user_district and not garden_district:
            return (
                "আপনার প্রশ্নের জন্য আগে জেলা বা এলাকার নাম দিন, অথবা মাই গার্ডেন থেকে একটি সেভড গার্ডেন সিলেক্ট করুন। "
                "যদি আপনি গার্ডেন সিলেক্ট না করেন, তাহলে দয়া করে জেলায় (জেলা/এলাকা) নামটি লিখুন।"
            )

        district = user_district or garden_district
        if district:
            try:
                weather_data = get_weather(district)
                soil_info = get_soil_by_district(district)
                satellite_info = analyze_satellite()
            except Exception:
                weather_data = None
                soil_info = None

        prompt = build_prompt(
            user_message,
            weather_data,
            soil_info,
            satellite_info,
            scan_context,
            garden_location=garden_location,
            garden_description=garden_description,
        )

        try:
            chat = self.client.chats.create(
                model=self.model_name,
                config={"temperature": 0.2},
            )
            response = chat.send_message(prompt)

            ai_response = self._extract_text(response)
            if not ai_response:
                return "I could not get an answer from the Gemini API. Please try again later."

            return ai_response
        except APIError as exc:
            return f"Gemini API error: {exc}"
        except Exception as exc:
            return f"Chatbot request failed: {exc}"


if __name__ == "__main__":
    chatbot = ChatbotBackend()
    if not chatbot.is_ready():
        print("Error: Gemini API key is not configured in src/chatbot_backend.py.")
        sys.exit(1)

    print("🤖 Gemini AI Chatbot initialized! Type 'exit' or 'quit' to stop.")
    print("-" * 60)

    while True:
        try:
            user_input = input("\nYou: ")
            if user_input.strip().lower() in ["exit", "quit"]:
                print("Goodbye!")
                break
            if not user_input.strip():
                continue

            ai_response = chatbot.send_message(user_input)
            print(f"AI: {ai_response}")

        except KeyboardInterrupt:
            print("\nGoodbye!")
            break
        except Exception as exc:
            print(f"\nAn error occurred: {exc}")
