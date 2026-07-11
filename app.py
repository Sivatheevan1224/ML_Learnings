import os
import sys
from flask import Flask, request, render_template
from src.pipeline.predict_pipeline import CustomData, PredictPipeline

application = Flask(__name__)
app = application

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predictdata', methods=['GET', 'POST'])
def predict_datapoint():
    if request.method == 'GET':
        return render_template('home.html', results=None)
    else:
        try:
            data = CustomData(
                V1=float(request.form.get('V1')),
                V2=float(request.form.get('V2')),
                V3=float(request.form.get('V3')),
                V4=float(request.form.get('V4')),
                V5=float(request.form.get('V5')),
                Amount=float(request.form.get('Amount'))
            )
            final_new_data_df = data.get_data_as_data_frame()
            predict_pipeline = PredictPipeline()
            prediction_output_results = predict_pipeline.predict(final_new_data_df)
            
            # Extract scalar prediction
            final_inference_output_result = int(prediction_output_results[0])
            return render_template('home.html', results=final_inference_output_result)
        except Exception as e:
            return f"An error occurred during prediction: {str(e)}", 500

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=8085, debug=True)
