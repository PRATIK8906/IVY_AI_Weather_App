
import time
import traceback
import streamlit as st
import requests
import openai

from openai import OpenAI


# ==========================================================
# 1. STREAMLIT CONFIGURATION
# ==========================================================

st.set_page_config(
    page_title="AI Weather Forecast App",
    page_icon="🌤️",
    layout="centered"
)

st.title("🌤️ AI Weather Forecast App")

st.write(
    "Enter your city name to view current weather conditions "
    "and a seven-day forecast."
)


# ==========================================================
# 2. NVIDIA API CONFIGURATION
# ==========================================================

try:

    NVIDIA_API_KEY = st.secrets["NVIDIA_API_KEY"]

    if not NVIDIA_API_KEY.strip():
        raise ValueError("NVIDIA API Key is empty.")

except Exception:

    st.error(
        "NVIDIA API Key not found. "
        "Please check your .streamlit/secrets.toml file."
    )

    st.stop()


MODEL = "nvidia/nemotron-3.5-lightning-30b-a3b"

client = OpenAI(
    api_key=NVIDIA_API_KEY,
    base_url="https://integrate.api.nvidia.com/v1",
)


# ==========================================================
# 3. CITY INPUT SECTION
# ==========================================================

city = st.text_input(
    "Enter City Name:",
    placeholder="Example: Kolkata, Durgapur, Delhi"
)

check_weather = st.button(
    "Check Weather 🌤️",
    use_container_width=True
)


# ==========================================================
# 4. WEATHER CONDITION DESCRIPTION
# ==========================================================

def get_weather_description(code):

    weather_codes = {

        0: "Clear Sky",
        1: "Mainly Clear",
        2: "Partly Cloudy",
        3: "Overcast",

        45: "Fog",
        48: "Depositing Rime Fog",

        51: "Light Drizzle",
        53: "Moderate Drizzle",
        55: "Dense Drizzle",

        56: "Freezing Drizzle",
        57: "Heavy Freezing Drizzle",

        61: "Slight Rain",
        63: "Moderate Rain",
        65: "Heavy Rain",

        66: "Freezing Rain",
        67: "Heavy Freezing Rain",

        71: "Slight Snowfall",
        73: "Moderate Snowfall",
        75: "Heavy Snowfall",
        77: "Snow Grains",

        80: "Slight Rain Showers",
        81: "Moderate Rain Showers",
        82: "Violent Rain Showers",

        85: "Slight Snow Showers",
        86: "Heavy Snow Showers",

        95: "Thunderstorm",
        96: "Thunderstorm with Hail",
        99: "Heavy Thunderstorm with Hail"
    }

    return weather_codes.get(
        int(code),
        "Unknown Weather Condition"
    )


# ==========================================================
# 5. WIND DIRECTION
# ==========================================================

def get_wind_direction(degrees):

    directions = [
        "N", "NE", "E", "SE",
        "S", "SW", "W", "NW"
    ]

    index = int((degrees + 22.5) / 45) % 8

    return directions[index]


# ==========================================================
# 6. CITY GEOCODING API
# ==========================================================

@st.cache_data(ttl=3600)
def get_city_coordinates(city_name):

    url = "https://geocoding-api.open-meteo.com/v1/search"

    params = {
        "name": city_name,
        "count": 1,
        "language": "en",
        "format": "json"
    }

    response = requests.get(
        url,
        params=params,
        timeout=15
    )

    response.raise_for_status()

    data = response.json()

    results = data.get("results", [])

    if not results:

        raise ValueError(
            f"City '{city_name}' was not found. "
            "Please enter a valid city name."
        )

    return results[0]


# ==========================================================
# 7. WEATHER DATA API
# ==========================================================

@st.cache_data(ttl=600)
def get_weather_data(latitude, longitude):

    url = "https://api.open-meteo.com/v1/forecast"

    params = {

        "latitude": latitude,
        "longitude": longitude,

        "current": (
            "temperature_2m,"
            "relative_humidity_2m,"
            "apparent_temperature,"
            "is_day,"
            "precipitation,"
            "weather_code,"
            "wind_speed_10m,"
            "wind_direction_10m"
        ),

        "daily": (
            "weather_code,"
            "temperature_2m_max,"
            "temperature_2m_min,"
            "precipitation_probability_max,"
            "sunrise,"
            "sunset"
        ),

        "timezone": "auto",
        "forecast_days": 7,

        "temperature_unit": "celsius",
        "wind_speed_unit": "kmh"

    }

    response = requests.get(
        url,
        params=params,
        timeout=20
    )

    response.raise_for_status()

    data = response.json()

    if "current" not in data:
        raise ValueError(
            "Weather information is unavailable."
        )

    if "daily" not in data:
        raise ValueError(
            "Weather forecast information is unavailable."
        )

    return data


# ==========================================================
# 8. NVIDIA AI WEATHER ANALYSIS
# ==========================================================

def generate_ai_weather_summary(
    city_name,
    current,
    daily,
    timezone
):

    current_condition = get_weather_description(
        current["weather_code"]
    )

    forecast_details = []

    for i in range(len(daily["time"])):

        forecast_details.append(
            f"""
            Date: {daily['time'][i]}
            Condition: {get_weather_description(daily['weather_code'][i])}
            Maximum Temperature: {daily['temperature_2m_max'][i]} °C
            Minimum Temperature: {daily['temperature_2m_min'][i]} °C
            Rain Probability: {daily['precipitation_probability_max'][i]}%
            """
        )

    forecast_text = "\n".join(forecast_details)

    prompt = f"""
    You are a professional weather information assistant.

    Analyse the following actual weather information.

    LOCATION: {city_name}

    TIMEZONE: {timezone}

    CURRENT WEATHER:

    Temperature: {current['temperature_2m']} °C
    Feels Like: {current['apparent_temperature']} °C
    Humidity: {current['relative_humidity_2m']}%
    Condition: {current_condition}
    Wind Speed: {current['wind_speed_10m']} km/h
    Wind Direction: {current['wind_direction_10m']} degrees
    Precipitation: {current['precipitation']} mm

    SEVEN-DAY FORECAST:

    {forecast_text}

    PROVIDE THE FOLLOWING ANALYSIS:

    1. Current weather overview.
    2. Temperature and humidity analysis.
    3. Wind and precipitation analysis.
    4. Seven-day weather forecast summary.
    5. Important weather changes.
    6. Clothing and outdoor activity suggestions.

    IMPORTANT:
    Only use the weather information provided above.
    Never invent temperatures or weather predictions.
    Keep your explanation concise and practical.
    """

    # Simple NVIDIA API request.
    # Avoid unnecessary additional parameters.

    response = client.chat.completions.create(

        model=MODEL,

        messages=[
            {
                "role": "system",
                "content": (
                    "You are a professional weather assistant. "
                    "Provide accurate, clear and useful weather "
                    "explanations. Never invent weather data."
                )
            },
            {
                "role": "user",
                "content": prompt
            }
        ],

        max_tokens=10000,

        stream=False
    )

    if not response.choices:

        raise RuntimeError(
            "NVIDIA returned no response choices."
        )

    result = response.choices[0].message.content

    if not result or not result.strip():

        raise RuntimeError(
            "NVIDIA returned an empty AI response."
        )

    return result, response.choices[0].finish_reason


# ==========================================================
# 9. DETAILED NVIDIA ERROR REPORTING
# ==========================================================

def get_nvidia_error_details(error):

    details = [
        f"Exception Type: {type(error).__name__}",
        f"Error Message: {repr(error)}"
    ]

    if isinstance(error, openai.APIStatusError):

        details.append(
            f"HTTP Status Code: {error.status_code}"
        )

        details.append(
            f"Response Body: {repr(error.body)}"
        )

        details.append(
            f"Request ID: {getattr(error, 'request_id', None)}"
        )

    elif isinstance(error, openai.APIConnectionError):

        details.append(
            f"Connection Cause: {repr(error.__cause__)}"
        )

    details.append(
        "\nFULL TRACEBACK:\n" + traceback.format_exc()
    )

    return "\n\n".join(details)


# ==========================================================
# 10. RETRY NVIDIA AI REQUEST
# ==========================================================

def generate_ai_with_retry(
    city_name,
    current,
    daily,
    timezone,
    max_retries=3
):

    retryable_codes = {
        408, 429, 500, 502, 503, 504
    }

    last_error = None

    for attempt in range(1, max_retries + 1):

        try:

            return generate_ai_weather_summary(
                city_name,
                current,
                daily,
                timezone
            )

        except openai.APIStatusError as error:

            last_error = error

            if (
                error.status_code not in retryable_codes
                or attempt == max_retries
            ):
                raise

            time.sleep(2 ** attempt)

        except openai.APIConnectionError as error:

            last_error = error

            if attempt == max_retries:
                raise

            time.sleep(2 ** attempt)

    raise last_error


# ==========================================================
# 11. FETCH WEATHER WHEN BUTTON IS CLICKED
# ==========================================================

if check_weather:

    # Clear previous results

    st.session_state.pop("weather_result", None)
    st.session_state.pop("weather_location", None)
    st.session_state.pop("weather_ai", None)
    st.session_state.pop("weather_ai_error", None)
    st.session_state.pop("weather_finish_reason", None)

    if not city.strip():

        st.warning("Please enter a city name.")

    else:

        try:

            # ------------------------------------------
            # STEP 1: CITY LOCATION
            # ------------------------------------------

            with st.spinner("Finding city location..."):

                location = get_city_coordinates(
                    city.strip()
                )

            latitude = location["latitude"]
            longitude = location["longitude"]

            city_name = location["name"]
            state_name = location.get("admin1", "")
            country_name = location.get("country", "")

            location_parts = [
                city_name,
                state_name,
                country_name
            ]

            full_location = ", ".join(
                part for part in location_parts if part
            )


            # ------------------------------------------
            # STEP 2: GET WEATHER DATA
            # ------------------------------------------

            with st.spinner(
                "Fetching current weather and forecast..."
            ):

                weather_data = get_weather_data(
                    latitude,
                    longitude
                )


            # Save weather results

            st.session_state["weather_result"] = weather_data

            st.session_state["weather_location"] = {
                "name": full_location,
                "timezone": weather_data.get(
                    "timezone",
                    location.get("timezone", "Unknown")
                )
            }


            # ------------------------------------------
            # STEP 3: NVIDIA AI ANALYSIS
            # ------------------------------------------

            try:

                with st.spinner(
                    "NVIDIA AI is analysing the weather..."
                ):

                    ai_summary, finish_reason = generate_ai_with_retry(

                        city_name=full_location,

                        current=weather_data["current"],

                        daily=weather_data["daily"],

                        timezone=weather_data.get(
                            "timezone",
                            "Unknown"
                        )

                    )

                st.session_state["weather_ai"] = ai_summary

                st.session_state["weather_finish_reason"] = (
                    finish_reason
                )

            except Exception as ai_error:

                st.session_state["weather_ai_error"] = (
                    get_nvidia_error_details(ai_error)
                )

        except requests.exceptions.RequestException as api_error:

            st.error(
                "Unable to connect to the weather service. "
                "Please check your internet connection."
            )

            with st.expander("Weather API Error Details"):
                st.code(str(api_error))

        except ValueError as validation_error:

            st.error(str(validation_error))

        except Exception as error:

            st.error(
                f"Application Error: {str(error)}"
            )

            with st.expander("Technical Error Details"):
                st.exception(error)


# ==========================================================
# 12. DISPLAY WEATHER RESULTS
# ==========================================================

if st.session_state.get("weather_result"):

    weather_data = st.session_state["weather_result"]

    location_info = st.session_state["weather_location"]

    current = weather_data["current"]

    daily = weather_data["daily"]

    # ----------------------------------------------
    # LOCATION
    # ----------------------------------------------

    st.divider()

    st.subheader("📍 Weather Information")

    st.write(
        f"**Location:** {location_info['name']}"
    )

    st.write(
        f"**Timezone:** {location_info['timezone']}"
    )

    st.write(
        f"**Last Weather Data Time:** {current['time']}"
    )


    # ----------------------------------------------
    # WEATHER CONDITION
    # ----------------------------------------------

    condition = get_weather_description(
        current["weather_code"]
    )

    st.markdown(f"### {condition}")


    # ----------------------------------------------
    # CURRENT WEATHER METRICS
    # ----------------------------------------------

    st.subheader("Current Conditions")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Temperature",
        f"{current['temperature_2m']} °C"
    )

    col2.metric(
        "Feels Like",
        f"{current['apparent_temperature']} °C"
    )

    col3.metric(
        "Humidity",
        f"{current['relative_humidity_2m']}%"
    )


    col4, col5, col6 = st.columns(3)

    col4.metric(
        "Wind Speed",
        f"{current['wind_speed_10m']} km/h"
    )

    col5.metric(
        "Wind Direction",
        get_wind_direction(
            current["wind_direction_10m"]
        )
    )

    col6.metric(
        "Precipitation",
        f"{current['precipitation']} mm"
    )


    # ----------------------------------------------
    # SEVEN-DAY FORECAST
    # ----------------------------------------------

    st.divider()

    st.subheader("📅 Seven-Day Weather Forecast")

    forecast_rows = []

    for i, forecast_date in enumerate(daily["time"]):

        forecast_rows.append({

            "Date": forecast_date,

            "Weather": get_weather_description(
                daily["weather_code"][i]
            ),

            "Maximum (°C)": daily["temperature_2m_max"][i],

            "Minimum (°C)": daily["temperature_2m_min"][i],

            "Rain Probability (%)": (
                daily["precipitation_probability_max"][i]
            )

        })

    st.dataframe(
        forecast_rows,
        use_container_width=True,
        hide_index=True
    )


    # ----------------------------------------------
    # SUNRISE AND SUNSET
    # ----------------------------------------------

    if daily.get("sunrise") and daily.get("sunset"):

        st.subheader("🌅 Sunrise & Sunset")

        sunrise_col, sunset_col = st.columns(2)

        sunrise_col.metric(
            "Sunrise Today",
            daily["sunrise"][0].split("T")[-1]
        )

        sunset_col.metric(
            "Sunset Today",
            daily["sunset"][0].split("T")[-1]
        )


    # ----------------------------------------------
    # NVIDIA AI WEATHER ANALYSIS
    # ----------------------------------------------

    st.divider()

    st.subheader("🤖 NVIDIA AI Weather Analysis")

    if st.session_state.get("weather_ai"):

        st.success(
            "AI weather analysis generated successfully."
        )

        st.markdown(
            st.session_state["weather_ai"]
        )

        if st.session_state.get("weather_finish_reason") == "length":

            st.warning(
                "The AI response reached its token limit "
                "and may be incomplete."
            )

    elif st.session_state.get("weather_ai_error"):

        st.warning(
            "Weather information was retrieved successfully, "
            "but NVIDIA AI could not generate the explanation."
        )

        with st.expander(
            "Technical Error Details",
            expanded=True
        ):

            st.code(
                st.session_state["weather_ai_error"],
                language="text"
            )


    # ----------------------------------------------
    # DATA SOURCE
    # ----------------------------------------------

    st.divider()

    st.caption(
        "Weather data provided by Open-Meteo. "
        "AI explanation generated using NVIDIA Nemotron."
    )


# ==========================================================
# 13. INITIAL APPLICATION MESSAGE
# ==========================================================

else:

    st.info(
        "Enter a city name and click Check Weather "
        "to retrieve current weather conditions."
    )
