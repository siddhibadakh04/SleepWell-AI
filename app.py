from flask import Flask, render_template, request, session, send_file
from io import BytesIO
from xml.sax.saxutils import escape

from reportlab.lib.pagesizes import A4
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    ListFlowable,
    ListItem
)
from reportlab.lib.styles import (
    getSampleStyleSheet,
    ParagraphStyle
)
from reportlab.lib import colors

import pandas as pd
import joblib
import os


# --------------------------------------------------
# FLASK CONFIGURATION
# --------------------------------------------------

app = Flask(__name__, template_folder='templates')

app.secret_key = "sleepwell_ai_project_secret_key"


# --------------------------------------------------
# LOAD TRAINED MACHINE LEARNING MODEL
# --------------------------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(
    BASE_DIR,
    "Models",
    "best_sleepwell_model.pkl"
)

model = joblib.load(MODEL_PATH)


# --------------------------------------------------
# HOME PAGE
# --------------------------------------------------

@app.route('/')
def home():
    return render_template('index.html')


# --------------------------------------------------
# SLEEP DISORDER PREDICTION
# --------------------------------------------------

@app.route('/predict', methods=['POST'])
def predict():

    try:

        # Collect user input
        data = {

            'Gender': request.form['Gender'],

            'Age': float(request.form['Age']),

            'Occupation': request.form['Occupation'],

            'Sleep Duration': float(
                request.form['Sleep_Duration']
            ),

            'Quality of Sleep': int(
                request.form['Quality_of_Sleep']
            ),

            'Physical Activity Level': int(
                request.form['Physical_Activity']
            ),

            'Stress Level': int(
                request.form['Stress_Level']
            ),

            'BMI Category': request.form['BMI_Category'],

            'Heart Rate': int(
                request.form['Heart_Rate']
            ),

            'Daily Steps': int(
                request.form['Daily_Steps']
            ),

            'Systolic_BP': int(
                request.form['Systolic_BP']
            ),

            'Diastolic_BP': int(
                request.form['Diastolic_BP']
            )

        }

        # Prevent division by zero
        if data['Diastolic_BP'] <= 0:
            return "Invalid diastolic blood pressure.", 400

        if data['Sleep Duration'] <= 0:
            return "Invalid sleep duration.", 400

        # Feature engineering
        data['BP_Ratio'] = (
            data['Systolic_BP'] /
            data['Diastolic_BP']
        )

        data['Pulse_Pressure'] = (
            data['Systolic_BP'] -
            data['Diastolic_BP']
        )

        data['Sleep_Activity_Index'] = (
            data['Sleep Duration'] *
            data['Physical Activity Level']
        )

        data['Stress_Sleep_ratio'] = (
            data['Stress Level'] /
            data['Sleep Duration']
        )

        # Convert input into DataFrame
        input_df = pd.DataFrame([data])

        # Generate prediction
        prediction = int(model.predict(input_df)[0])

        # Generate prediction probability
        probability = float(
            model.predict_proba(input_df)[0][1]
        ) * 100

        probability = round(probability, 2)

        # Prediction result
        if prediction == 1:

            result = "Possible Sleep Disorder"
            risk = "Elevated Risk"

        else:

            result = "No Sleep Disorder Detected"
            risk = "Lower Predicted Risk"

        # Lifestyle recommendations
        recommendations = []

        if data['Sleep Duration'] < 7:

            recommendations.append(
                "Aim for 7–9 hours of sleep regularly."
            )

        if data['Stress Level'] >= 7:

            recommendations.append(
                "Consider relaxation techniques such as "
                "meditation or deep breathing."
            )

        if data['Physical Activity Level'] < 30:

            recommendations.append(
                "Consider adding regular physical activity "
                "to your daily routine."
            )

        if data['Quality of Sleep'] < 6:

            recommendations.append(
                "Maintain a consistent bedtime and create "
                "a comfortable sleep environment."
            )

        if not recommendations:

            recommendations.append(
                "Continue maintaining healthy sleep "
                "and lifestyle habits."
            )

        # Save report information in session
        session['report_data'] = {

            'prediction': result,

            'risk': risk,

            'probability': probability,

            'recommendations': recommendations,

            'sleep_duration': data['Sleep Duration'],

            'sleep_quality': data['Quality of Sleep'],

            'stress_level': data['Stress Level'],

            'physical_activity': data['Physical Activity Level'],

            'age': data['Age'],

            'occupation': data['Occupation']

        }

        # Display result page
        return render_template(

            'result.html',

            prediction=result,

            risk=risk,

            probability=probability,

            recommendations=recommendations

        )

    except Exception as e:

        app.logger.exception("Prediction failed")

        return f"Prediction Error: {str(e)}", 500


# --------------------------------------------------
# DOWNLOAD PDF REPORT
# --------------------------------------------------

@app.route('/download_report')
def download_report():

    try:

        # Retrieve report data
        report_data = session.get('report_data')

        if not report_data:

            return (
                "Please complete a sleep assessment first.",
                400
            )

        # Create PDF in memory
        buffer = BytesIO()

        doc = SimpleDocTemplate(

            buffer,

            pagesize=A4,

            rightMargin=45,

            leftMargin=45,

            topMargin=45,

            bottomMargin=45

        )

        # PDF styles
        styles = getSampleStyleSheet()

        title_style = ParagraphStyle(

            'TitleStyle',

            parent=styles['Title'],

            textColor=colors.HexColor('#102b4c'),

            fontSize=22,

            spaceAfter=20

        )

        heading_style = ParagraphStyle(

            'HeadingStyle',

            parent=styles['Heading2'],

            textColor=colors.HexColor('#168f91'),

            spaceBefore=15,

            spaceAfter=10

        )

        content = []

        # Report title
        content.append(
            Paragraph("SleepWell AI", title_style)
        )

        content.append(
            Paragraph(
                "Intelligent Sleep Health Assessment Report",
                styles['Heading2']
            )
        )

        content.append(Spacer(1, 20))

        # Prediction summary
        content.append(
            Paragraph(
                "Prediction Summary",
                heading_style
            )
        )

        content.append(
            Paragraph(
                f"Predicted Result: "
                f"{escape(str(report_data['prediction']))}",
                styles['Normal']
            )
        )

        content.append(
            Paragraph(
                f"Risk Classification: "
                f"{escape(str(report_data['risk']))}",
                styles['Normal']
            )
        )

        content.append(
            Paragraph(
                f"Estimated Disorder Probability: "
                f"{report_data['probability']}%",
                styles['Normal']
            )
        )

        # Lifestyle information
        content.append(
            Paragraph(
                "Lifestyle Information",
                heading_style
            )
        )

        details = [

            f"Age: {report_data['age']}",

            f"Occupation: "
            f"{escape(str(report_data['occupation']))}",

            f"Sleep Duration: "
            f"{report_data['sleep_duration']} hours",

            f"Sleep Quality: "
            f"{report_data['sleep_quality']}/10",

            f"Stress Level: "
            f"{report_data['stress_level']}/10",

            f"Physical Activity: "
            f"{report_data['physical_activity']} minutes"

        ]

        for detail in details:

            content.append(
                Paragraph(detail, styles['Normal'])
            )

            content.append(Spacer(1, 6))

        # Recommendations
        content.append(
            Paragraph(
                "Sleep Wellness Recommendations",
                heading_style
            )
        )

        recommendation_items = [

            ListItem(
                Paragraph(
                    escape(str(item)),
                    styles['Normal']
                )
            )

            for item in report_data['recommendations']

        ]

        content.append(
            ListFlowable(
                recommendation_items,
                bulletType='bullet'
            )
        )

        content.append(Spacer(1, 25))

        # Disclaimer
        content.append(
            Paragraph(

                "<b>Disclaimer:</b> This report is generated "
                "by an educational Machine Learning project. "
                "It is not a medical diagnosis or a substitute "
                "for professional medical advice.",

                styles['Normal']

            )
        )

        content.append(Spacer(1, 20))

        # Footer
        content.append(
            Paragraph(
                "Generated by SleepWell AI | 2026",
                styles['Italic']
            )
        )

        # Build PDF
        doc.build(content)

        buffer.seek(0)

        # Send downloadable PDF
        return send_file(

            buffer,

            as_attachment=True,

            download_name='SleepWell_AI_Assessment_Report.pdf',

            mimetype='application/pdf'

        )

    except Exception as e:

        app.logger.exception("PDF report generation failed")

        return f"PDF Generation Error: {str(e)}", 500


# --------------------------------------------------
# RUN FLASK APPLICATION
# --------------------------------------------------

if __name__ == '__main__':

    app.run(debug=True)