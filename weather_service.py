"""
Weather Service Module using OpenWeatherMap API
Requires free API key from https://openweathermap.org/api
"""

import requests
from datetime import datetime, timedelta
import json

class OpenWeatherService:
    def __init__(self, api_key):
        """
        Initialize with your OpenWeatherMap API key
        Get your free key at: https://home.openweathermap.org/api_keys
        """
        self.api_key = api_key
        self.base_url = "https://api.openweathermap.org/data/2.5"
        self.geocoding_url = "http://api.openweathermap.org/geo/1.0/direct"
    
    def get_coordinates(self, location_name):
        """
        Convert location name to latitude/longitude
        Example: "Mumbai" → (19.0760, 72.8777)
        """
        try:
            params = {
                'q': location_name,
                'limit': 1,
                'appid': self.api_key
            }
            response = requests.get(self.geocoding_url, params=params)
            data = response.json()
            
            if data and len(data) > 0:
                result = data[0]
                return {
                    'latitude': result['lat'],
                    'longitude': result['lon'],
                    'name': result['name'],
                    'country': result.get('country', '')
                }
            return None
        except Exception as e:
            print(f"Geocoding error: {e}")
            return None
    
    def get_current_weather(self, latitude, longitude, units='metric'):
        """
        Get current weather conditions
        units: 'metric' for Celsius, 'imperial' for Fahrenheit
        """
        try:
            params = {
                'lat': latitude,
                'lon': longitude,
                'appid': self.api_key,
                'units': units
            }
            
            response = requests.get(f"{self.base_url}/weather", params=params)
            data = response.json()
            
            if response.status_code != 200:
                print(f"API Error: {data.get('message', 'Unknown error')}")
                return None
            
            return {
                'temperature': round(data['main']['temp'], 1),
                'feels_like': round(data['main']['feels_like'], 1),
                'temp_min': round(data['main']['temp_min'], 1),
                'temp_max': round(data['main']['temp_max'], 1),
                'humidity': data['main']['humidity'],
                'pressure': data['main']['pressure'],
                'wind_speed': data['wind']['speed'],
                'wind_degree': data['wind'].get('deg', 0),
                'clouds': data['clouds']['all'],
                'condition': data['weather'][0]['description'].capitalize(),
                'condition_main': data['weather'][0]['main'],
                'icon': data['weather'][0]['icon'],
                'sunrise': datetime.fromtimestamp(data['sys']['sunrise']).strftime('%H:%M'),
                'sunset': datetime.fromtimestamp(data['sys']['sunset']).strftime('%H:%M'),
                'name': data.get('name', '')
            }
            
        except Exception as e:
            print(f"Current weather error: {e}")
            return None
    
    def get_weather_forecast(self, latitude, longitude, days=5, units='metric'):
        """
        Get weather forecast for given coordinates
        OpenWeatherMap free tier provides 5-day forecast (3-hour intervals)
        """
        try:
            params = {
                'lat': latitude,
                'lon': longitude,
                'appid': self.api_key,
                'units': units,
                'cnt': days * 8  # 8 readings per day (every 3 hours)
            }
            
            response = requests.get(f"{self.base_url}/forecast", params=params)
            data = response.json()
            
            if response.status_code != 200:
                print(f"API Error: {data.get('message', 'Unknown error')}")
                return None
            
            # Group forecast by day
            daily_forecast = {}
            
            for item in data['list']:
                date = item['dt_txt'].split(' ')[0]  # YYYY-MM-DD
                
                if date not in daily_forecast:
                    daily_forecast[date] = {
                        'temps': [],
                        'humidity': [],
                        'wind_speed': [],
                        'conditions': [],
                        'rain': 0,
                        'precipitation': 0
                    }
                
                daily_forecast[date]['temps'].append(item['main']['temp'])
                daily_forecast[date]['humidity'].append(item['main']['humidity'])
                daily_forecast[date]['wind_speed'].append(item['wind']['speed'])
                daily_forecast[date]['conditions'].append(item['weather'][0]['description'])
                
                # Rain accumulation
                if 'rain' in item and '3h' in item['rain']:
                    daily_forecast[date]['rain'] += item['rain']['3h']
                if 'snow' in item and '3h' in item['snow']:
                    daily_forecast[date]['precipitation'] += item['snow']['3h']
            
            # Process daily summary
            forecast = []
            for date, data in list(daily_forecast.items())[:days]:
                # Get most common condition
                from collections import Counter
                most_common_condition = Counter(data['conditions']).most_common(1)[0][0]
                
                forecast.append({
                    'date': date,
                    'day_name': datetime.strptime(date, '%Y-%m-%d').strftime('%A'),
                    'temp_max': round(max(data['temps']), 1),
                    'temp_min': round(min(data['temps']), 1),
                    'temp_avg': round(sum(data['temps']) / len(data['temps']), 1),
                    'humidity': round(sum(data['humidity']) / len(data['humidity']), 0),
                    'wind_speed': round(sum(data['wind_speed']) / len(data['wind_speed']), 1),
                    'rain': round(data['rain'], 1),
                    'snow': round(data['precipitation'], 1),
                    'condition': most_common_condition.capitalize(),
                    'condition_code': self._get_condition_code(most_common_condition)
                })
            
            # Generate alerts
            alerts = self._generate_alerts(forecast)
            
            return {
                'forecast': forecast,
                'alerts': alerts
            }
            
        except Exception as e:
            print(f"Forecast error: {e}")
            return None
    
    def get_air_quality(self, latitude, longitude):
        """
        Get air quality data (PM2.5, PM10, etc.)
        Requires separate API call
        """
        try:
            params = {
                'lat': latitude,
                'lon': longitude,
                'appid': self.api_key
            }
            
            response = requests.get("http://api.openweathermap.org/data/2.5/air_pollution", params=params)
            data = response.json()
            
            if response.status_code != 200:
                return None
            
            aqi = data['list'][0]['main']['aqi']
            components = data['list'][0]['components']
            
            aqi_description = {
                1: 'Good',
                2: 'Fair',
                3: 'Moderate',
                4: 'Poor',
                5: 'Very Poor'
            }
            
            return {
                'aqi': aqi,
                'description': aqi_description.get(aqi, 'Unknown'),
                'pm2_5': components.get('pm2_5', 0),
                'pm10': components.get('pm10', 0),
                'co': components.get('co', 0),
                'no2': components.get('no2', 0),
                'o3': components.get('o3', 0)
            }
            
        except Exception as e:
            print(f"Air quality error: {e}")
            return None
    
    def _get_condition_code(self, condition):
        """Convert weather condition to simplified code"""
        condition_lower = condition.lower()
        
        if 'clear' in condition_lower or 'sun' in condition_lower:
            return 'clear'
        elif 'cloud' in condition_lower:
            return 'clouds'
        elif 'rain' in condition_lower or 'drizzle' in condition_lower:
            return 'rain'
        elif 'thunder' in condition_lower:
            return 'thunderstorm'
        elif 'snow' in condition_lower:
            return 'snow'
        elif 'mist' in condition_lower or 'fog' in condition_lower:
            return 'mist'
        else:
            return 'unknown'
    
    def _generate_alerts(self, forecast):
        """
        Generate weather-based alerts for farmers
        """
        alerts = []
        
        for day in forecast[:3]:  # Check first 3 days
            date = day['date']
            
            # Heat alert (temp > 35°C)
            if day['temp_max'] > 35:
                alerts.append({
                    'type': 'heat',
                    'severity': 'warning',
                    'date': date,
                    'message': f"High temperature alert: {day['temp_max']}°C expected. Ensure adequate irrigation."
                })
            elif day['temp_max'] > 40:
                alerts.append({
                    'type': 'heat',
                    'severity': 'critical',
                    'date': date,
                    'message': f"Extreme heat warning: {day['temp_max']}°C. Protect crops with shade net or mulch."
                })
            
            # Frost alert (temp < 2°C)
            if day['temp_min'] < 2:
                alerts.append({
                    'type': 'frost',
                    'severity': 'warning',
                    'date': date,
                    'message': f"Frost alert: Temperature may drop to {day['temp_min']}°C. Cover sensitive crops."
                })
            
            # Heavy rain alert (>20mm)
            if day['rain'] > 20:
                alerts.append({
                    'type': 'rain',
                    'severity': 'warning',
                    'date': date,
                    'message': f"Heavy rain expected: {day['rain']}mm. Ensure proper drainage."
                })
            elif day['rain'] > 50:
                alerts.append({
                    'type': 'rain',
                    'severity': 'critical',
                    'date': date,
                    'message': f"Extreme rainfall warning: {day['rain']}mm. Risk of waterlogging."
                })
            
            # High wind alert
            if day['wind_speed'] > 30:
                alerts.append({
                    'type': 'wind',
                    'severity': 'warning',
                    'date': date,
                    'message': f"Strong winds: {day['wind_speed']} km/h. Secure vulnerable crops."
                })
            
            # Disease risk (high humidity + moderate temp)
            if day['humidity'] > 80 and 15 < day['temp_max'] < 30:
                alerts.append({
                    'type': 'disease_risk',
                    'severity': 'advisory',
                    'date': date,
                    'message': "High humidity with moderate temperature - fungal disease risk elevated. Consider preventive spraying."
                })
        
        return alerts
    
    def get_weather_by_city(self, city_name, days=5):
        """
        Get complete weather data for a city name
        One-call method: geocode + fetch current + forecast
        """
        # Get coordinates
        location = self.get_coordinates(city_name)
        if not location:
            return {'error': f"City '{city_name}' not found"}
        
        # Get current weather
        current = self.get_current_weather(location['latitude'], location['longitude'])
        
        # Get forecast
        forecast_data = self.get_weather_forecast(location['latitude'], location['longitude'], days)
        
        return {
            'location': {
                'name': location['name'],
                'country': location['country'],
                'lat': location['latitude'],
                'lon': location['longitude']
            },
            'current': current,
            'forecast': forecast_data['forecast'] if forecast_data else None,
            'alerts': forecast_data['alerts'] if forecast_data else []
        }
    
    def get_irrigation_advice(self, forecast, crop_type):
        """
        Generate irrigation advice based on weather forecast
        """
        if not forecast or len(forecast) == 0:
            return "Unable to generate irrigation advice"
        
        # Check next 3 days
        next_3_days = forecast[:3]
        
        rain_expected = sum(day['rain'] for day in next_3_days)
        avg_temp = sum(day['temp_max'] for day in next_3_days) / len(next_3_days)
        avg_humidity = sum(day['humidity'] for day in next_3_days) / len(next_3_days)
        
        advice = {
            'rain_expected_mm': round(rain_expected, 1),
            'avg_temperature': round(avg_temp, 1),
            'avg_humidity': round(avg_humidity, 0),
            'recommendation': '',
            'urgency': ''
        }
        
        if rain_expected > 20:
            advice['recommendation'] = f"Heavy rain expected ({rain_expected}mm). Skip irrigation. Ensure field drainage."
            advice['urgency'] = 'low'
        elif rain_expected > 10:
            advice['recommendation'] = f"Light rain expected ({rain_expected}mm). Reduce irrigation by 50%."
            advice['urgency'] = 'medium'
        elif avg_temp > 35:
            advice['recommendation'] = f"High temperature ({avg_temp}°C). Increase irrigation frequency. Water in early morning."
            advice['urgency'] = 'high'
        elif avg_temp > 30:
            advice['recommendation'] = f"Warm conditions ({avg_temp}°C). Maintain regular irrigation schedule."
            advice['urgency'] = 'medium'
        else:
            advice['recommendation'] = f"Moderate conditions. Follow normal irrigation schedule for {crop_type}."
            advice['urgency'] = 'low'
        
        # Crop-specific advice
        crop_advice = {
            'Wheat': 'Wheat needs critical irrigation at crown root initiation and flowering stages.',
            'Rice': 'Rice requires standing water. Maintain 2-5 cm water level.',
            'Maize': 'Maize is sensitive to drought during tasseling and silking.',
            'Cotton': 'Avoid irrigation during flowering. Critical at boll formation.',
            'Potato': 'Regular moisture needed. Avoid waterlogging.',
            'Sugarcane': 'Requires consistent moisture. Irrigate every 10-15 days.',
            'Tomato': 'Avoid fluctuations in soil moisture to prevent cracking.'
        }
        
        advice['crop_specific'] = crop_advice.get(crop_type, 'Monitor soil moisture regularly.')
        
        return advice


# Test the module
if __name__ == "__main__":
    # Replace with your actual API key
    API_KEY = "39bbc0850e031ffb8960280c172522d2"  # Get from https://home.openweathermap.org/api_keys
    
    weather = OpenWeatherService(API_KEY)
    
    # Test with a city
    print("Testing OpenWeatherMap service...")
    result = weather.get_weather_by_city("Mumbai", 5)
    
    if result and 'error' not in result:
        print(f"\n📍 Location: {result['location']['name']}, {result['location']['country']}")
        
        if result['current']:
            print(f"\n🌡️ Current Weather:")
            print(f"   Temperature: {result['current']['temperature']}°C")
            print(f"   Condition: {result['current']['condition']}")
            print(f"   Humidity: {result['current']['humidity']}%")
            print(f"   Wind: {result['current']['wind_speed']} km/h")
        
        if result['forecast']:
            print(f"\n📅 5-Day Forecast:")
            for day in result['forecast']:
                print(f"   {day['date']} ({day['day_name']}): {day['temp_min']}°C - {day['temp_max']}°C, {day['condition']}")
        
        if result['alerts']:
            print(f"\n⚠️ Alerts:")
            for alert in result['alerts']:
                print(f"   • {alert['message']}")
        
        # Test irrigation advice
        if result['forecast']:
            advice = weather.get_irrigation_advice(result['forecast'], 'Wheat')
            print(f"\n💧 Irrigation Advice:")
            print(f"   {advice['recommendation']}")
    else:
        print(f"Error: {result.get('error', 'Unknown error')}")