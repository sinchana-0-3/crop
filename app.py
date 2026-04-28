from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

# Load trained model and label encoder
model = pickle.load(open("crop_model.pkl", "rb"))
label_encoder = pickle.load(open("label_encoder.pkl", "rb"))

# Crop information for ALL crops in the dataset
crop_info = {
    "rice": {"description": "Rice is a staple food crop grown in warm and humid climates.", "season": "Kharif", "water": "High water requirement", "uses": "Food grain"},
    "wheat": {"description": "Wheat is a major cereal crop grown in cool climates.", "season": "Rabi", "water": "Moderate water requirement", "uses": "Flour, bread, pasta"},
    "maize": {"description": "Maize is a versatile crop used for food and fodder.", "season": "Kharif", "water": "Moderate water requirement", "uses": "Food, fodder, starch"},
    "cotton": {"description": "Cotton is an important fiber crop.", "season": "Kharif", "water": "Moderate to high water requirement", "uses": "Textiles"},
    "sugarcane": {"description": "Sugarcane is a tropical crop grown for sugar production.", "season": "Annual", "water": "Very high water requirement", "uses": "Sugar, jaggery, ethanol"},
    "banana": {"description": "Banana is a tropical fruit crop grown in warm regions.", "season": "All seasons", "water": "High water requirement", "uses": "Fruit, chips"},
    "mango": {"description": "Mango is a popular tropical fruit known as the king of fruits.", "season": "Summer", "water": "Moderate water requirement", "uses": "Fresh fruit, juice"},
    "apple": {"description": "Apple is a temperate fruit crop grown in cool regions.", "season": "Winter", "water": "Moderate water requirement", "uses": "Fresh fruit, juice"},
    "orange": {"description": "Orange is a citrus fruit grown in subtropical climates.", "season": "Winter", "water": "Moderate water requirement", "uses": "Fresh fruit, juice"},
    "grapes": {"description": "Grapes are fruit crops grown in dry climates.", "season": "Summer", "water": "Low to moderate water requirement", "uses": "Fruit, wine"},
    "pomegranate": {"description": "Pomegranate is a drought-tolerant fruit crop.", "season": "All seasons", "water": "Low water requirement", "uses": "Fresh fruit, juice"},
    "watermelon": {"description": "Watermelon is a summer fruit with high water content.", "season": "Summer", "water": "Moderate water requirement", "uses": "Fresh fruit"},
    "muskmelon": {"description": "Muskmelon is a warm-season fruit crop.", "season": "Summer", "water": "Moderate water requirement", "uses": "Fresh fruit"},
    "papaya": {"description": "Papaya is a fast-growing tropical fruit crop.", "season": "All seasons", "water": "Moderate water requirement", "uses": "Fresh fruit"},
    "coconut": {"description": "Coconut is a perennial tropical plantation crop.", "season": "All seasons", "water": "High water requirement", "uses": "Oil, food, fiber"},
    "coffee": {"description": "Coffee is a plantation crop grown in shaded regions.", "season": "Kharif", "water": "Moderate rainfall required", "uses": "Beverage"},
    "jute": {"description": "Jute is a fiber crop grown in humid regions.", "season": "Kharif", "water": "High water requirement", "uses": "Ropes, bags"},
    "chickpea": {"description": "Chickpea is a pulse crop grown in dry regions.", "season": "Rabi", "water": "Low water requirement", "uses": "Dal, flour"},
    "kidneybeans": {"description": "Kidney beans are protein-rich pulse crops.", "season": "Kharif", "water": "Moderate water requirement", "uses": "Food"},
    "lentil": {"description": "Lentil is a pulse crop grown in cool climates.", "season": "Rabi", "water": "Low water requirement", "uses": "Dal"},
    "mungbean": {"description": "Mung bean is a short-duration pulse crop.", "season": "Kharif", "water": "Low water requirement", "uses": "Dal, sprouts"},
    "blackgram": {"description": "Black gram is a pulse crop grown in warm climates.", "season": "Kharif", "water": "Low water requirement", "uses": "Dal"},
    "mothbeans": {"description": "Moth beans are drought-resistant pulse crops.", "season": "Kharif", "water": "Very low water requirement", "uses": "Dal"},
    "pigeonpeas": {"description": "Pigeon pea is a legume crop grown in tropical regions.", "season": "Kharif", "water": "Low water requirement", "uses": "Dal"}
}

# Mapping crops to image filenames
crop_images = {
    "rice": "rice.jpg", "wheat": "wheat.jpg", "maize": "maize.jpg",
    "cotton": "cotton.jpg", "sugarcane": "sugarcane.jpg", "banana": "banana.jpg",
    "mango": "mango.jpg", "apple": "apple.jpg", "orange": "orange.jpg",
    "grapes": "grapes.jpg", "pomegranate": "pomegranate.jpg", "watermelon": "watermelon.jpg",
    "muskmelon": "muskmelon.jpg", "papaya": "papaya.jpg", "coconut": "coconut.jpg",
    "coffee": "coffee.jpg", "jute": "jute.jpg", "chickpea": "chickpea.jpg",
    "kidneybeans": "kidneybeans.jpg", "lentil": "lentil.jpg", "mungbean": "mungbean.jpg",
    "blackgram": "blackgram.jpg", "mothbeans": "mothbeans.jpg", "pigeonpeas": "pigeonpeas.jpg"
}

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        N = float(request.form["N"])
        P = float(request.form["P"])
        K = float(request.form["K"])
        temperature = float(request.form["temperature"])
        humidity = float(request.form["humidity"])
        ph = float(request.form["ph"])
        rainfall = float(request.form["rainfall"])

        # Dataset limits validation
        if not (0 <= N <= 150 and 0 <= P <= 150 and 0 <= K <= 150):
            raise ValueError("N, P, K must be between 0 and 150")
        if not (0 <= temperature <= 60):
            raise ValueError("Temperature out of range")
        if not (0 <= humidity <= 100):
            raise ValueError("Humidity out of range")
        if not (0 <= ph <= 10):
            raise ValueError("pH must be between 0 and 10")
        if not (0 <= rainfall <= 300):
            raise ValueError("Rainfall out of range")

        # Predict crop
        input_data = np.array([[N, P, K, temperature, humidity, ph, rainfall]])
        prediction = model.predict(input_data)
        crop = label_encoder.inverse_transform(prediction)[0]

        # Get crop info
        info = crop_info.get(crop.lower())

        # <--- Add this line here
        image_file = crop_images.get(crop.lower(), "default.jpg")  # Fallback image if missing

        # Render result template
        return render_template("result.html", crop=crop, info=info, image_file=image_file)

    except Exception as e:
        return render_template(
            "index.html",
            error="❌ Invalid input! Please enter values within dataset limits."
        )

if __name__ == "__main__":
    app.run(debug=True)
