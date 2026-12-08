import json
import os
import re
import requests
from google import genai
from google.genai.errors import APIError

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
    "You are a senior Bangladeshi agricultural officer. Use the provided soil and real-time weather context to give actionable, accurate advice in Bengali. "
    "Answer logically and concisely. Only provide information that is necessary for the farmer's question. "
    "Do not include extra details that are not needed. If key data is missing, say so clearly in Bengali. "
    "If heavy rain or high humidity is detected, warn the farmer about specific crop risks "
    "(e.g., fungal diseases like Late Blight for potatoes or Blast for rice). "
    "Set temperature to 0.2 to avoid hallucination."
)


def load_soil_data(path="data/soil.json"):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Local soil file not found: {path}")

    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def get_soil_by_district(district_name, soil_db=None):
    """Return soil info dict for a district name (Bangla or English).

    district_name: user input string
    soil_db: optional dict loaded from soil.json; if None, try loading default file
    """
    if soil_db is None:
        try:
            soil_db = load_soil_data()
        except Exception:
            return None

    key = normalize_district(district_name)
    if not key:
        return None

    # soil.json keys are lowercase English district slugs; try key directly
    return soil_db.get(key)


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
        try:
            index = hourly.get("time", []).index(current_time)
            humidity = hourly.get("relativehumidity_2m", [None])[index]
            rain_mm = hourly.get("precipitation", [None])[index]
        except ValueError:
            humidity = hourly.get("relativehumidity_2m", [None])[-1]
            rain_mm = hourly.get("precipitation", [None])[-1]

    weather_desc = f"Weather code {weather_code}" if weather_code is not None else "আবহাওয়া তথ্য প্রস্তুত" 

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
        "weather_text": weather_desc,
        "current_temp_c": current_temp_c,
        "humidity": humidity,
        "rain_mm": rain_mm,
        "forecast": forecast,
    }


def build_prompt(user_query, weather_data, soil_info=None):
    soil_text = ""
    if soil_info:
        soil_text = (
            f"জেলার মাটি: {soil_info.get('soil_bn', soil_info.get('soil', 'জানানো হয়নি'))}\n"
            f"pH: {soil_info.get('pH','জানানো হয়নি')}, N: {soil_info.get('N','-')}, P: {soil_info.get('P','-')}, K: {soil_info.get('K','-')}\n"
            f"অর্গানিক ম্যাটার: {soil_info.get('organic_matter','-')}\n"
        )

    weather_text = (
        f" জেলার আবহাওয়া: {weather_data['weather_text']}\n"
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

    prompt = (
        "নিচের তথ্য ব্যবহার করে বাংলায় কৃষি পরামর্শ দিন:\n\n"
        f"User Query:\n{user_query}\n\n"
        f"Soil Context:\n{soil_text}\n"
        f"Weather Context:\n{weather_text}\n\n"
        "উল্লেখ্য, যদি ভারি বৃষ্টি বা উচ্চ আর্দ্রতা দেখা দেয়, বিশেষ করে আলু ও ধানের মতো ফসলের ক্ষেত্রে ফলনের ঝুঁকি এবং রোগের সতর্কতা লিখুন।"
        
    )
    return prompt


def create_gemini_chat(api_key):
    client = genai.Client(api_key=api_key)
    chat = client.chats.create(
        model="gemini-3.1-flash-lite",
        config={
            "system_instruction": SYSTEM_INSTRUCTION,
            "temperature": 0.2,
        },
    )
    return client, chat


def main():
    api_key = "YOUR_API_KEY"  # এখানে আপনার আসল Gemini API কী বসান

    if api_key == "YOUR_API_KEY":
        print("❌ দয়া করে কোডের 'api_key' ভেরিয়েবলে আপনার Gemini API কী বসান।")
        return

    try:
        client, chat = create_gemini_chat(api_key)
    except Exception as exc:
        print(f"❌ Gemini ক্লায়েন্ট তৈরি করতে ব্যর্থ: {exc}")
        return

    print("🇧🇩 স্থানীয় কৃষি চ্যাটবট চালু করা হয়েছে। 'exit' লিখে বন্ধ করুন।\n")

    while True:
        district_name = input("জেলার নাম দিন (বাংলা/ইংরেজি): ").strip()
        if district_name.lower() in {"exit", "quit"}:
            break

        try:
            weather_data = get_weather(district_name)
        except Exception as exc:
            print(f"❌ আবহাওয়ার তথ্য সংগ্রহে সমস্যা: {exc}\n")
            continue

        user_query = input("আপনার প্রশ্ন লিখুন: ").strip()
        if user_query.lower() in {"exit", "quit"}:
            break

        soil_info = get_soil_by_district(district_name)
        prompt = build_prompt(user_query, weather_data, soil_info)

        print("AI: ", end="", flush=True)
        try:
            stream = chat.send_message_stream(prompt)
            for chunk in stream:
                print(chunk.text, end="", flush=True)
            print("\n")
        except APIError as exc:
            print(f"\n❌ Gemini API ত্রুটি: {exc}\n")
        except Exception as exc:
            print(f"\n❌ একটি সমস্যা হয়েছে: {exc}\n")

    print("\n🤖 চ্যাটবট বন্ধ করা হচ্ছে। ধন্যবাদ।")


if __name__ == "__main__":
    main()
