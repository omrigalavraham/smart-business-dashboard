# pdf_generator.py

import io
import os
from datetime import datetime
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (
    SimpleDocTemplate, Table, TableStyle, Paragraph,
    Spacer, PageBreak, Image
)
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.enums import TA_RIGHT, TA_CENTER
from PIL import Image as PILImage
import pandas as pd
import plotly.express as px


def get_bidi_text(text):
    """
    מסדר טקסט עברי בצורה נכונה (מימין לשמאל)
    """
    try:
        from bidi.algorithm import get_display
        import arabic_reshaper
        # Reshape Arabic/Hebrew text
        reshaped_text = arabic_reshaper.reshape(str(text))
        # Apply bidi algorithm
        bidi_text = get_display(reshaped_text)
        return bidi_text
    except Exception as e:
        # אם נכשל, החזר את הטקסט כמות שהוא
        return str(text)


class HebrewPDFReport:
    """
    מחלקה ליצירת דוח PDF בעברית עם תמיכה בתרשימים
    """

    def __init__(self):
        self.buffer = io.BytesIO()
        self.pagesize = A4
        self.width, self.height = self.pagesize
        self.elements = []
        self.setup_hebrew_font()
        self.styles = getSampleStyleSheet()
        self.create_custom_styles()

    def setup_hebrew_font(self):
        """
        טוען פונט Arial שתומך בעברית
        """
        try:
            import platform

            # זיהוי מערכת ההפעלה
            system = platform.system()

            if system == 'Windows':
                arial_path = r'C:\Windows\Fonts\arial.ttf'
                arial_bold_path = r'C:\Windows\Fonts\arialbd.ttf'
            elif system == 'Linux':
                # נסה מיקומים שונים ב-Linux
                possible_paths = [
                    '/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf',
                    '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
                ]
                arial_path = next((p for p in possible_paths if os.path.exists(p)), None)
                arial_bold_path = arial_path  # אותו פונט
            else:  # macOS
                arial_path = '/Library/Fonts/Arial.ttf'
                arial_bold_path = '/Library/Fonts/Arial Bold.ttf'

            if arial_path and os.path.exists(arial_path):
                pdfmetrics.registerFont(TTFont('HebrewFont', arial_path))
                self.hebrew_font = 'HebrewFont'

                if arial_bold_path and os.path.exists(arial_bold_path):
                    pdfmetrics.registerFont(TTFont('HebrewFont-Bold', arial_bold_path))
                    self.hebrew_font_bold = 'HebrewFont-Bold'
                else:
                    self.hebrew_font_bold = 'HebrewFont'
            else:
                raise FileNotFoundError("לא נמצא פונט מתאים")

        except Exception as e:
            print(f"⚠️ שגיאה בטעינת פונט עברי: {e}")
            print("משתמש בפונט ברירת מחדל - העברית עלולה להיראות לא תקין")
            self.hebrew_font = 'Helvetica'
            self.hebrew_font_bold = 'Helvetica-Bold'

    def create_custom_styles(self):
        """
        יוצר סגנונות מותאמים אישית לטקסט עברי
        """
        self.styles.add(ParagraphStyle(
            name='HebrewTitle',
            parent=self.styles['Title'],
            fontName=self.hebrew_font_bold,
            fontSize=24,
            alignment=TA_CENTER,
            spaceAfter=30,
            textColor=colors.HexColor('#1f77b4')
        ))

        self.styles.add(ParagraphStyle(
            name='HebrewHeading',
            parent=self.styles['Heading1'],
            fontName=self.hebrew_font_bold,
            fontSize=16,
            alignment=TA_RIGHT,
            spaceAfter=12,
            textColor=colors.HexColor('#2c3e50')
        ))

        self.styles.add(ParagraphStyle(
            name='HebrewBody',
            parent=self.styles['Normal'],
            fontName=self.hebrew_font,
            fontSize=11,
            alignment=TA_RIGHT,
            spaceAfter=10
        ))

        self.styles.add(ParagraphStyle(
            name='HebrewSmall',
            parent=self.styles['Normal'],
            fontName=self.hebrew_font,
            fontSize=9,
            alignment=TA_RIGHT,
            textColor=colors.grey
        ))

    def add_title_page(self, title, subtitle, date_range):
        """
        מוסיף עמוד שער
        """
        self.elements.append(Spacer(1, 2 * inch))
        self.elements.append(Paragraph(get_bidi_text(title), self.styles['HebrewTitle']))
        self.elements.append(Spacer(1, 0.3 * inch))
        self.elements.append(Paragraph(get_bidi_text(subtitle), self.styles['HebrewBody']))
        self.elements.append(Spacer(1, 0.2 * inch))
        self.elements.append(Paragraph(get_bidi_text(f"תקופת הדוח: {date_range}"), self.styles['HebrewBody']))
        self.elements.append(Paragraph(
            get_bidi_text(f"נוצר בתאריך: {datetime.now().strftime('%d/%m/%Y %H:%M')}"),
            self.styles['HebrewSmall']
        ))
        self.elements.append(PageBreak())

    def add_heading(self, text, icon=""):
        """
        מוסיף כותרת עם אייקון אופציונלי
        """
        heading_text = f"{icon} {text}" if icon else text
        self.elements.append(Paragraph(get_bidi_text(heading_text), self.styles['HebrewHeading']))
        self.elements.append(Spacer(1, 0.1 * inch))

    def add_paragraph(self, text):
        """
        מוסיף פסקה
        """
        self.elements.append(Paragraph(get_bidi_text(str(text)), self.styles['HebrewBody']))
        self.elements.append(Spacer(1, 0.1 * inch))

    def add_metrics_table(self, metrics_dict):
        """
        מוסיף טבלת מטריקות (מפתח: ערך)
        """
        data = [[get_bidi_text(k), str(v)] for k, v in metrics_dict.items()]

        table = Table(data, colWidths=[3 * inch, 2 * inch])
        table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, -1), colors.HexColor('#f8f9fa')),
            ('TEXTCOLOR', (0, 0), (-1, -1), colors.black),
            ('ALIGN', (0, 0), (-1, -1), 'RIGHT'),
            ('FONTNAME', (0, 0), (-1, -1), self.hebrew_font),
            ('FONTSIZE', (0, 0), (-1, -1), 12),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 12),
            ('GRID', (0, 0), (-1, -1), 1, colors.grey)
        ]))

        self.elements.append(table)
        self.elements.append(Spacer(1, 0.2 * inch))

    def add_plotly_chart(self, fig, width=6 * inch, height=4 * inch):
        """
        ממיר תרשים Plotly לתמונה ומוסיף אותו ל-PDF
        """
        try:
            # עדכן את ה-layout של הגרף לוודא צבעים
            fig.update_layout(
                plot_bgcolor='white',
                paper_bgcolor='white',
                font=dict(color='black'),
                showlegend=True,
                legend=dict(
                    bgcolor='white',
                    bordercolor='black',
                    borderwidth=1
                )
            )

            # ייצא עם רזולוציה גבוהה ובצבע
            img_bytes = fig.to_image(
                format="png",
                width=1200,  # רזולוציה גבוהה יותר
                height=800,
                scale=2  # הכפל את הרזולוציה
            )

            pil_img = PILImage.open(io.BytesIO(img_bytes))
            temp_buffer = io.BytesIO()
            pil_img.save(temp_buffer, format='PNG')
            temp_buffer.seek(0)
            img = Image(temp_buffer, width=width, height=height)
            self.elements.append(img)
            self.elements.append(Spacer(1, 0.2 * inch))
        except Exception as e:
            self.add_paragraph(f"[שגיאה בטעינת תרשים: {str(e)}]")

    def add_data_table(self, df, max_rows=10):
        """
        מוסיף טבלת נתונים מ-DataFrame
        """
        df_display = df.head(max_rows)

        # המר headers לעברית עם bidi
        headers = [get_bidi_text(col) for col in df_display.columns]
        data = [headers] + df_display.values.tolist()

        table = Table(data)
        table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#1f77b4')),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
            ('ALIGN', (0, 0), (-1, -1), 'RIGHT'),
            ('FONTNAME', (0, 0), (-1, 0), self.hebrew_font_bold),
            ('FONTNAME', (0, 1), (-1, -1), self.hebrew_font),
            ('FONTSIZE', (0, 0), (-1, -1), 10),
            ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
            ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
            ('GRID', (0, 0), (-1, -1), 1, colors.grey)
        ]))

        self.elements.append(table)
        self.elements.append(Spacer(1, 0.2 * inch))

    def add_page_break(self):
        """
        מוסיף מעבר עמוד
        """
        self.elements.append(PageBreak())

    def build(self, filename=None):
        """
        בונה את ה-PDF ומחזיר את ה-buffer
        """
        if filename:
            doc = SimpleDocTemplate(filename, pagesize=self.pagesize)
        else:
            doc = SimpleDocTemplate(self.buffer, pagesize=self.pagesize)

        doc.build(self.elements)

        if not filename:
            self.buffer.seek(0)
            return self.buffer

        return None


def generate_full_report(df, start_year, end_year, insights=None, recommendations=None,
                         forecast_data=None, anomaly_data=None):
    """
    מייצר דוח PDF מלא עם כל הניתוחים
    """

    report = HebrewPDFReport()

    # עמוד שער
    report.add_title_page(
        title="דוח ניתוח שרשרת אספקה",
        subtitle="ניתוח מקיף של מכירות, לוגיסטיקה ותחזיות",
        date_range=f"{start_year} - {end_year}"
    )

    # עמוד 1: סיכום מנהלים
    report.add_heading("סיכום מנהלים")

    metrics = {}
    if 'sales' in df.columns:
        metrics['סה"כ הכנסות'] = f"${df['sales'].sum():,.0f}"
        metrics['הכנסה ממוצעת ליום'] = f"${df.groupby('order_date')['sales'].sum().mean():,.0f}"

    if 'order_id' in df.columns:
        metrics['סה"כ הזמנות'] = f"{df['order_id'].nunique():,}"

    if 'delivery_status' in df.columns:
        late_rate = (df['delivery_status'] == 'Late delivery').mean() * 100
        metrics['אחוז משלוחים מאוחרים'] = f"{late_rate:.1f}%"

    if 'shipping_duration_days' in df.columns:
        metrics['זמן משלוח ממוצע'] = f"{df['shipping_duration_days'].mean():.1f} ימים"

    if 'order_customer_id' in df.columns:
        metrics['מספר לקוחות ייחודיים'] = f"{df['order_customer_id'].nunique():,}"

    report.add_metrics_table(metrics)
    report.add_page_break()

    # עמוד 2-3: ניתוח מכירות
    report.add_heading("ניתוח מכירות ומוצרים")

    # גרף מכירות לפי קטגוריה
    if 'category_name' in df.columns and 'sales' in df.columns:
        report.add_paragraph("התפלגות מכירות לפי קטגוריית מוצר:")
        sales_by_category = df.groupby('category_name')['sales'].sum().sort_values(ascending=False).reset_index()
        fig = px.bar(sales_by_category, x='category_name', y='sales',
                     title='מכירות לפי קטגוריה')
        report.add_plotly_chart(fig)

    # גרף עוגה
    if 'customer_segment' in df.columns and 'sales' in df.columns:
        report.add_paragraph("התפלגות מכירות לפי סוג לקוח:")
        sales_by_segment = df.groupby('customer_segment')['sales'].sum().reset_index()
        fig = px.pie(sales_by_segment, names='customer_segment', values='sales',
                     title='התפלגות מכירות לפי סגמנט')
        report.add_plotly_chart(fig)

    # טבלת מוצרים
    if 'product_name' in df.columns and 'sales' in df.columns:
        report.add_paragraph("10 המוצרים הנמכרים ביותר:")
        top_products = df.groupby('product_name')['sales'].sum().sort_values(ascending=False).head(10).reset_index()
        top_products.columns = ['שם המוצר', 'סה"כ מכירות']
        top_products['סה"כ מכירות'] = top_products['סה"כ מכירות'].apply(lambda x: f"${x:,.0f}")
        report.add_data_table(top_products, max_rows=10)

    report.add_page_break()

    # עמוד 4: לוגיסטיקה
    report.add_heading("ניתוח ביצועי לוגיסטיקה ומשלוחים")

    if 'shipping_duration_days' in df.columns:
        report.add_paragraph("התפלגות זמני משלוח (בימים):")
        filtered_days = df['shipping_duration_days'].dropna()
        filtered_days = filtered_days[(filtered_days >= 0) & (filtered_days <= 20)]
        fig = px.histogram(filtered_days, nbins=20, title='התפלגות זמני משלוח')
        report.add_plotly_chart(fig)

    logistics_metrics = {}
    if 'shipping_duration_days' in df.columns:
        logistics_metrics['זמן משלוח מינימלי'] = f"{df['shipping_duration_days'].min():.0f} ימים"
        logistics_metrics['זמן משלוח מקסימלי'] = f"{df['shipping_duration_days'].max():.0f} ימים"
        logistics_metrics['חציון זמן משלוח'] = f"{df['shipping_duration_days'].median():.1f} ימים"

    if logistics_metrics:
        report.add_metrics_table(logistics_metrics)

    report.add_page_break()

    # תובנות
    if insights:
        report.add_heading("תובנות מרכזיות (AI)")
        report.add_paragraph(insights)
        report.add_page_break()

    # המלצות
    if recommendations:
        report.add_heading("המלצות אסטרטגיות (AI)")
        report.add_paragraph(recommendations)
        report.add_page_break()

    # חיזוי
    if forecast_data:
        report.add_heading("חיזוי מכירות עתידי")
        report.add_paragraph(f"חיזוי עבור קטגוריה: {forecast_data.get('category', 'N/A')}")

        if 'total_predicted_sales' in forecast_data:
            forecast_metrics = {
                'הכנסות צפויות': f"${forecast_data['total_predicted_sales']:,.0f}",
                'חודש השיא הצפוי': forecast_data.get('peak_month', 'N/A')
            }
            report.add_metrics_table(forecast_metrics)

        if 'fig' in forecast_data:
            report.add_paragraph("גרף תחזית:")
            report.add_plotly_chart(forecast_data['fig'], width=6.5 * inch, height=4 * inch)

        report.add_page_break()

    # אנומליות
    if anomaly_data and not anomaly_data.get('results_df', pd.DataFrame()).empty:
        report.add_heading("זיהוי אנומליות")

        results_df = anomaly_data.get('results_df')
        summary = anomaly_data.get('summary', '')

        report.add_paragraph(f"זוהו {len(results_df)} אנומליות במערכת.")

        if summary:
            report.add_paragraph("סיכום AI:")
            report.add_paragraph(summary)

        if 'fig' in anomaly_data:
            report.add_paragraph("המחשה ויזואלית:")
            report.add_plotly_chart(anomaly_data['fig'], width=6.5 * inch, height=4 * inch)

        if not results_df.empty:
            report.add_paragraph("רשימת אנומליות שזוהו:")
            display_df = results_df.head(15).copy()
            display_df.columns = ['קבוצה', 'תאריך', 'ערך בפועל', 'גבול עליון', 'גבול תחתון']
            report.add_data_table(display_df, max_rows=15)

    return report.build()