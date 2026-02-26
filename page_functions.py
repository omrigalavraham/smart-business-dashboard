import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from prophet import Prophet
from prophet.plot import plot_plotly
from sklearn.metrics import mean_absolute_percentage_error
import numpy as np
from ai_agent import create_agent
import hashlib
from datetime import datetime
from langchain_core.messages import HumanMessage, AIMessage
import math
from scipy import stats
from scipy.optimize import brute
try:
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    HAS_STATSMODELS = True
except ImportError:
    HAS_STATSMODELS = False


# ✅ פונקציית עזר לטעינת הסוכן - רק פעם אחת!
@st.cache_resource
def get_cached_agent(_df_hash, df_page):
    """טוען סוכן AI ושומר אותו ב-cache"""
    return create_agent(df_page)


def get_agent_for_data(df_page):
    """מחזיר סוכן מ-cache או יוצר חדש אם צריך"""
    if df_page is None or df_page.empty:
        return None

    df_hash = hashlib.md5(pd.util.hash_pandas_object(df_page).values).hexdigest()
    return get_cached_agent(df_hash, df_page)


# =============================================================================
# דף 1: סקירה כללית (Overview)
# =============================================================================

def overview_page():
    st.title("🚀 לוח בקרה ניהולי (Executive Dashboard)")
    st.markdown("### תמונת מצב עסקית בזמן אמת")

    # 1. שליפת הנתונים
    df_trans = st.session_state.get('df_transactions')
    df_products = st.session_state.get('df_full')

    if df_trans is None or df_products is None:
        st.warning("⚠️ אין נתונים להצגה. נא לטעון קבצים בעמוד הראשי.")
        return

    # --- סרגל סינון ---
    with st.expander("📅 סינון תקופה וסוכנים", expanded=False):
        col_filter1, col_filter2 = st.columns(2)
        with col_filter1:
            years = sorted(df_trans['year'].unique(), reverse=True)
            # ברירת מחדל: כל השנים (לבקשת המשתמש)
            default_year = years 
            selected_years = st.multiselect("בחר שנות פעילות:", years, default=default_year)
        with col_filter2:
            agents = ['כל הסוכנים'] + sorted(list(df_trans['agent'].unique()))
            selected_agent = st.selectbox("סינון לפי סוכן:", agents)

    # סינון הדאטה
    df_filtered = df_trans.copy()
    if selected_years:
        df_filtered = df_filtered[df_filtered['year'].isin(selected_years)]
    if selected_agent != 'כל הסוכנים':
        df_filtered = df_filtered[df_filtered['agent'] == selected_agent]

    if df_filtered.empty:
        st.info("אין נתונים להצגה בחתך שנבחר.")
        return

    st.markdown("---")

    # --- חלק 1: מדדי העל (KPIs) ---
    # חישובים
    total_revenue = df_filtered['sales_amount'].sum()
    total_profit = df_filtered['gross_profit'].sum()
    profit_margin = (total_profit / total_revenue * 100) if total_revenue > 0 else 0
    current_inventory_value = (df_products['stock_balance'] * df_products['purchase_price']).sum()
    
    # חישוב דלתא (השוואה לתקופה קודמת - אופציונלי)
    # לצורך הפשטות, נשווה לשנה קודמת אם נבחרה שנה אחת
    delta_revenue = None
    delta_profit = None
    
    if len(selected_years) == 1:
        prev_year = selected_years[0] - 1
        df_prev = df_trans[df_trans['year'] == prev_year]
        if selected_agent != 'כל הסוכנים':
            df_prev = df_prev[df_prev['agent'] == selected_agent]
            
        if not df_prev.empty:
            prev_revenue = df_prev['sales_amount'].sum()
            prev_profit = df_prev['gross_profit'].sum()
            
            if prev_revenue > 0:
                delta_revenue = f"{(total_revenue - prev_revenue) / prev_revenue * 100:.1f}%"
            if prev_profit > 0:
                delta_profit = f"{(total_profit - prev_profit) / prev_profit * 100:.1f}%"

    # תצוגת מדדים
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
            label="💰 הכנסות (מחזור)",
            value=f"₪{total_revenue:,.0f}",
            delta=delta_revenue,
            help="סה\"כ מכירות בתקופה שנבחרה. החץ מראה שינוי מול שנה קודמת."
        )

    with col2:
        st.metric(
            label="💵 רווח גולמי",
            value=f"₪{total_profit:,.0f}",
            delta=delta_profit,
            help="הכנסות פחות עלות הסחורה שנמכרה."
        )

    with col3:
        st.metric(
            label="📈 אחוז רווחיות",
            value=f"{profit_margin:.1f}%",
            delta=None, # אחוז רווחיות קשה להשוות בדלתא פשוטה
            help="כמה רווח נשאר מכל שקל של מכירה."
        )

    with col4:
        st.metric(
            label="📦 שווי מלאי נוכחי",
            value=f"₪{current_inventory_value:,.0f}",
            help="שווי כל הסחורה שיושבת כרגע במחסן (עלות קניה)."
        )

    # --- בדיקת רווחיות שלילית (דיבוג) ---
    if total_profit < 0:
        calculated_cost = total_revenue - total_profit
        st.warning(f"⚠️ **שים לב: הרווח הגולמי יצא שלילי!** (מינוס ₪{abs(total_profit):,.0f})")
        st.markdown(f"""
        זה אומר שעלות המוצרים שנמכרו גבוהה מסכום המכירה.
        
        **תחשיב שבוצע:**
        *   הכנסות: ₪{total_revenue:,.0f}
        *   פחות עלות סחורה: ₪{calculated_cost:,.0f}
        *   **תוצאה:** ₪{total_profit:,.0f}
        
        ייתכן שמיפית בטעות עמודת "מחיר יחידה" בתור "קנייה כוללת" או שהעלויות במערכת גבוהות מדי.
        """)
        
        with st.expander("📉 הצג עסקאות מפסידות (לצורך בדיקה)"):
            losing_trans = df_filtered[df_filtered['gross_profit'] < 0].copy()
            losing_trans = losing_trans[['product_id', 'product_name', 'transaction_date', 'sales_amount', 'total_cost', 'gross_profit']]
            st.dataframe(losing_trans.sort_values('gross_profit').head(50), use_container_width=True)

    # --- חלק 2: תובנות עסקיות (Insights Cards) ---
    st.markdown("### 💡 תובנות מפתח")
    
    insight_cols = st.columns(3)
    
    # תובנה 1: רווחיות
    with insight_cols[0]:
        if profit_margin < 20:
            st.error(f"⚠️ **רווחיות נמוכה ({profit_margin:.1f}%)**: יש לבדוק מוצרים מפסידים או לתמחר מחדש.")
        elif profit_margin > 40:
            st.success(f"✅ **רווחיות מצוינת ({profit_margin:.1f}%)**: העסק עובד ביעילות גבוהה.")
        else:
            st.info(f"ℹ️ **רווחיות סבירה ({profit_margin:.1f}%)**: עומד ביעדים המקובלים.")

    # תובנה 2: מלאי מת
    dead_stock_val = df_products[df_products['product_velocity'] == 'Dead']['inventory_value'].sum() if 'inventory_value' in df_products.columns else 0
    with insight_cols[1]:
        if dead_stock_val > 10000:
            st.warning(f"🛑 **מלאי מת גבוה**: ₪{dead_stock_val:,.0f} 'שוכבים' במחסן ללא תנועה.")
        else:
            st.success("✅ **ניהול מלאי תקין**: אין הצטברות חריגה של מלאי מת.")

    # תובנה 3: הזמנות דחופות
    urgent_orders = (df_products['recommended_order_qty'] > 0).sum() if 'recommended_order_qty' in df_products.columns else 0
    with insight_cols[2]:
        if urgent_orders > 0:
            st.error(f"🚨 **פעולה נדרשת**: {urgent_orders} מוצרים דורשים הזמנת מלאי מיידית.")
        else:
            st.success("✅ **מלאי מספק**: אין צורך בהזמנות דחופות כרגע.")

    st.markdown("---")

    # --- חלק 3: מגמות (Trends) ---
    st.subheader("📊 מגמת הכנסות ורווח")
    
    # הכנת נתונים לגרף
    df_filtered['month_date'] = df_filtered['date_obj'].dt.to_period('M').astype(str)
    monthly_data = df_filtered.groupby('month_date').agg({
        'sales_amount': 'sum',
        'gross_profit': 'sum'
    }).reset_index()
    
    # Sort for correct line plotting
    monthly_data = monthly_data.sort_values('month_date')

    # Remove extreme outliers for chart display (Clean Chart)
    if len(monthly_data) > 3:
        # Z-Score based filtering for visual clarity
        mean_val = monthly_data['sales_amount'].mean()
        std_val = monthly_data['sales_amount'].std()
        if std_val > 0:
            threshold = mean_val + (3 * std_val) # 3 Std Devs
            # Filter only for the chart, keep original data for totals
            monthly_data = monthly_data[monthly_data['sales_amount'] <= threshold]
    
    # Sort for correct line plotting
    monthly_data = monthly_data.sort_values('month_date')

    if not monthly_data.empty:
        fig = go.Figure()

        # אזור הכנסות (Area Chart למראה מודרני יותר)
        fig.add_trace(go.Scatter(
            x=monthly_data['month_date'],
            y=monthly_data['sales_amount'],
            name='הכנסות',
            fill='tozeroy',
            line=dict(color='#3498db', width=2),
            mode='lines+markers'
        ))

        # קו רווח
        fig.add_trace(go.Scatter(
            x=monthly_data['month_date'],
            y=monthly_data['gross_profit'],
            name='רווח גולמי',
            line=dict(color='#2ecc71', width=3),
            mode='lines+markers'
        ))

        fig.update_layout(
            xaxis_title='חודש',
            yaxis_title='סכום בש"ח',
            hovermode="x unified",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            margin=dict(l=20, r=20, t=40, b=20),
            height=400
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("אין מספיק נתונים להצגת גרף מגמה.")

    # --- חלק 4: טבלאות ממוקדות (Top Performers) ---
    c1, c2 = st.columns(2)

    with c1:
        st.subheader("🏆 המוצרים המובילים (לפי רווח)")
        top_products = df_filtered.groupby('product_name')[['gross_profit', 'sales_amount']].sum().nlargest(5, 'gross_profit').reset_index()
        
        # שימוש ב-st.data_editor במקום dataframe לתצוגה נקייה יותר (disabled)
        st.dataframe(
            top_products.style.format({
                'gross_profit': '₪{:,.0f}',
                'sales_amount': '₪{:,.0f}'
            }).background_gradient(subset=['gross_profit'], cmap='Greens'),
            use_container_width=True,
            column_config={
                "product_name": "שם מוצר",
                "gross_profit": "רווח נקי",
                "sales_amount": "מחזור מכירות"
            },
            hide_index=True
        )

    with c2:
        st.subheader("💼 ביצועי סוכנים מצטיינים")
        if 'agent' in df_filtered.columns:
            agent_perf = df_filtered.groupby('agent')[['gross_profit', 'sales_amount']].sum().reset_index()
            agent_perf['margin'] = (agent_perf['gross_profit'] / agent_perf['sales_amount'] * 100).fillna(0)
            agent_perf = agent_perf.sort_values('gross_profit', ascending=False).head(5)

            st.dataframe(
                agent_perf.style.format({
                    'gross_profit': '₪{:,.0f}',
                    'sales_amount': '₪{:,.0f}',
                    'margin': '{:.1f}%'
                }).background_gradient(subset=['margin'], cmap='Blues'),
                use_container_width=True,
                column_config={
                    "agent": "סוכן",
                    "gross_profit": "רווח",
                    "sales_amount": "מכירות",
                    "margin": "% רווחיות"
                },
                hide_index=True
            )

# =============================================================================
# דף 2: ניתוח מכירות (Sales Analysis)
# =============================================================================

def sales_analysis_page():
    st.title("🛍️ ניתוח מכירות וצמיחה")
    st.markdown("### מגמות מכירה וביצועים עסקיים")

    # שימוש בדאטה טרנזקציוני לניתוח מעמיק
    df = st.session_state.get('df_transactions')

    if df is None:
        st.warning("⚠️ אין נתונים להצגה. נא לטעון קבצים בעמוד הראשי.")
        return

    # --- פילטרים ---
    with st.expander("🎯 סינון נתונים מתקדם", expanded=False):
        col1, col2 = st.columns(2)
        with col1:
            years = sorted(df['year'].unique(), reverse=True)
            selected_years = st.multiselect("שנים:", years, default=years)
        with col2:
            agents = ['כל הסוכנים'] + sorted(list(df['agent'].unique()))
            selected_agent = st.selectbox("סוכן:", agents)

    # סינון
    df_filtered = df.copy()
    if selected_years:
        df_filtered = df_filtered[df_filtered['year'].isin(selected_years)]
    if selected_agent != 'כל הסוכנים':
        df_filtered = df_filtered[df_filtered['agent'] == selected_agent]

    if df_filtered.empty:
        st.info("אין נתונים להצגה.")
        return

    st.markdown("---")

    # --- מדדים (KPIs) ---
    total_sales = df_filtered['sales_amount'].sum()
    total_qty = df_filtered['quantity'].sum()
    total_txns = len(df_filtered)
    avg_ticket = total_sales / total_txns if total_txns > 0 else 0

    # חישוב צמיחה (אם נבחרו לפחות שנתיים)
    growth_val = None
    growth_str = "---"
    if len(selected_years) >= 2:
        latest_year = max(selected_years)
        prev_year = latest_year - 1
        if prev_year in selected_years:
            sales_latest = df_filtered[df_filtered['year'] == latest_year]['sales_amount'].sum()
            sales_prev = df_filtered[df_filtered['year'] == prev_year]['sales_amount'].sum()
            if sales_prev > 0:
                growth_val = ((sales_latest - sales_prev) / sales_prev) * 100
                growth_str = f"{growth_val:+.1f}%"

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("סה\"כ מכירות", f"₪{total_sales:,.0f}", help="סך כל המכירות בתקופה שנבחרה")
    c2.metric("כמות יחידות שנמכרו", f"{total_qty:,.0f}")
    c3.metric("מספר עסקאות", f"{total_txns:,}")
    c4.metric("צמיחה שנתית (YoY)", growth_str, delta=growth_val, help="שינוי במכירות מול השנה הקודמת (אם נבחרה)")

    st.markdown("---")

    # --- גרפים ---

    # 1. מכירות חודשיות - השוואה שנתית
    st.subheader("📅 השוואת מכירות חודשית")
    
    if len(selected_years) > 1:
        monthly_year_sales = df_filtered.groupby(['year', 'month'])['sales_amount'].sum().reset_index()
        # Sort and Filter Outliers
        monthly_year_sales = monthly_year_sales.sort_values(['year', 'month'])
        
        # Simple Outlier Removal only if max is absurdly high vs median (e.g. > 100x)
        if not monthly_year_sales.empty:
            median_sales = monthly_year_sales['sales_amount'].median()
            if median_sales > 0:
                 monthly_year_sales = monthly_year_sales[monthly_year_sales['sales_amount'] < median_sales * 50]

        fig_monthly = px.line(
            monthly_year_sales,
            x='month',
            y='sales_amount',
            color='year',
            title='ביצועים חודשיים לאורך השנים',
            labels={'month': 'חודש', 'sales_amount': 'מכירות', 'year': 'שנה'},
            markers=True,
            color_discrete_sequence=px.colors.qualitative.Safe
        )
    else:
        monthly_sales = df_filtered.groupby('month')['sales_amount'].sum().reset_index()
        fig_monthly = px.bar(
            monthly_sales,
            x='month',
            y='sales_amount',
            title='מכירות חודשיות',
            text_auto='.2s',
            color='sales_amount',
            color_continuous_scale='Blues'
        )

    fig_monthly.update_xaxes(dtick=1)
    st.plotly_chart(fig_monthly, use_container_width=True)

    # 2. מוצרים וסוכנים - Top 5
    col_top1, col_top2 = st.columns(2)

    with col_top1:
        st.subheader("🏆 5 המוצרים הנמכרים ביותר")
        top_products = df_filtered.groupby('product_name')['sales_amount'].sum().nlargest(5).reset_index()
        
        fig_top = px.bar(
            top_products,
            x='sales_amount',
            y='product_name',
            orientation='h',
            text='sales_amount',
            color='sales_amount',
            color_continuous_scale='Blues',
            labels={'sales_amount': 'מכירות', 'product_name': 'מוצר'}
        )
        fig_top.update_layout(yaxis={'categoryorder': 'total ascending'}, showlegend=False)
        fig_top.update_traces(texttemplate='₪%{text:,.0f}', textposition='outside')
        st.plotly_chart(fig_top, use_container_width=True)

    with col_top2:
        st.subheader("💼 ביצועי סוכנים")
        if len(agents) > 1:
            agent_sales = df_filtered.groupby('agent')['sales_amount'].sum().sort_values(ascending=False).head(5).reset_index()
            
            fig_agent = px.pie(
                agent_sales,
                names='agent',
                values='sales_amount',
                hole=0.4,
                color_discrete_sequence=px.colors.sequential.Blues_r
            )
            fig_agent.update_traces(textinfo='percent+label')
            st.plotly_chart(fig_agent, use_container_width=True)
        else:
            st.info("אין מספיק נתונים להשוואת סוכנים.")

    st.markdown("---")

    # 3. טבלת ניתוח מוצרים מלאה (הבקשה החדשה)
    st.subheader("📋 ניתוח מוצרים מפורט")
    
    # חישוב מספר החודשים הפעילים בתקופה שנבחרה (לצורך הממוצע)
    if 'date_obj' in df_filtered.columns:
        unique_months = df_filtered['date_obj'].dt.to_period('M').nunique()
    else:
        unique_months = 12 * len(selected_years) if selected_years else 1
    
    unique_months = max(1, unique_months) # למנוע חלוקה ב-0

    # קיבוץ לפי מוצר
    product_stats = df_filtered.groupby('product_name').agg({
        'sales_amount': 'sum',
        'quantity': 'sum',
        'product_id': 'first'
    }).reset_index()

    # חישוב ממוצעים
    product_stats['avg_monthly_qty'] = product_stats['quantity'] / unique_months
    product_stats['avg_price'] = product_stats['sales_amount'] / product_stats['quantity']

    # מיון לפי מכירות
    product_stats = product_stats.sort_values('sales_amount', ascending=False)

    # תצוגה
    st.dataframe(
        product_stats.style.format({
            'sales_amount': '₪{:,.0f}',
            'quantity': '{:,.0f}',
            'avg_monthly_qty': '{:,.1f}',
            'avg_price': '₪{:,.2f}'
        }).background_gradient(subset=['sales_amount'], cmap='Blues'),
        use_container_width=True,
        column_config={
            "product_name": "שם מוצר",
            "sales_amount": "סה\"כ מכירות",
            "quantity": "סה\"כ יחידות",
            "avg_monthly_qty": "ממוצע יחידות לחודש",
            "avg_price": "מחיר מכירה ממוצע",
            "product_id": "מקט"
        },
        hide_index=True
    )
    
    # כפתור הורדה
    csv = product_stats.to_csv(index=False).encode('utf-8-sig')
    st.download_button(
        label="📥 הורד טבלת מוצרים לאקסל",
        data=csv,
        file_name='products_sales_analysis.csv',
        mime='text/csv',
    )

    st.markdown("---")

    # --- טבלת פירוט ---
    with st.expander("📋 הצג טבלת עסקאות מפורטת"):
        display_cols = ['transaction_date', 'product_name', 'customer_name', 'quantity', 'sales_amount', 'agent']
        st.dataframe(
            df_filtered[display_cols].sort_values('transaction_date', ascending=False).style.format({
                'sales_amount': '₪{:,.2f}',
                'quantity': '{:,.0f}'
            }),
            use_container_width=True
        )


# =============================================================================
# דף 3: ניתוח מלאי (Inventory Analysis) - חדש!
# =============================================================================

def inventory_analysis_page():
    st.title("📦 ניתוח מלאי חכם (Smart Supply Chain)")
    st.markdown("### מרכז שליטה לניהול מלאי ורכש")

    df_full = st.session_state.get('df_full')
    df_trans = st.session_state.get('df_transactions')

    if df_full is None:
        st.warning("⚠️ אין נתונים להצגה. נא לטעון קבצים בעמוד הראשי.")
        return

    # --- חישוב מדדים מתקדמים (ABC-XYZ) ---
    with st.spinner("מנתח נתוני מלאי ומכירות (ABC-XYZ)..."):
        
        # 1. הכנת נתונים ל-ABC (לפי ערך מכירות)
        df_analysis = df_full.copy()
        
        # המרת מזהים למחרוזת למניעת בעיות מיזוג
        if 'product_id' in df_analysis.columns:
            df_analysis['product_id'] = df_analysis['product_id'].astype(str)
            
        if df_trans is not None:
            df_trans_calc = df_trans.copy()
            if 'product_id' in df_trans_calc.columns:
                df_trans_calc['product_id'] = df_trans_calc['product_id'].astype(str)
            
            # חישוב מכירות מחדש מהטרנזקציות (הכי מדויק)
            sales_per_product = df_trans_calc.groupby('product_id')['sales_amount'].sum().reset_index()
            sales_per_product.rename(columns={'sales_amount': 'calc_total_sales'}, inplace=True)
            
            # מיזוג
            df_analysis = df_analysis.merge(sales_per_product, on='product_id', how='left')
            df_analysis['total_sales'] = df_analysis['calc_total_sales'].fillna(df_analysis.get('total_sales', 0))
        
        # בדיקת קיום עמודת ערך מלאי
        if 'inventory_value' not in df_analysis.columns:
            if 'stock_balance' in df_analysis.columns and 'purchase_price' in df_analysis.columns:
                df_analysis['inventory_value'] = df_analysis['stock_balance'] * df_analysis['purchase_price']
            else:
                df_analysis['inventory_value'] = 0
        
        # בדיקת איכות נתונים - האם חסרים מחירי קנייה?
        missing_cost_count = 0
        if 'stock_balance' in df_analysis.columns and df_analysis['stock_balance'].sum() > 0:
            if df_analysis['inventory_value'].sum() == 0:
                missing_cost_count = len(df_analysis)
        
        # חישוב ABC
        df_analysis = df_analysis.sort_values('total_sales', ascending=False)
        df_analysis['cumulative_sales'] = df_analysis['total_sales'].cumsum()
        total_sales_all = df_analysis['total_sales'].sum()
        
        if total_sales_all > 0:
            df_analysis['sales_share'] = df_analysis['cumulative_sales'] / total_sales_all
        else:
            df_analysis['sales_share'] = 1.0 # מקרה קצה
        
        def get_abc_class(share):
            if share <= 0.80: return 'A'
            elif share <= 0.95: return 'B'
            else: return 'C'
            
        df_analysis['abc_class'] = df_analysis['sales_share'].apply(get_abc_class)
        
        # 2. חישוב XYZ (לפי שונות ביקוש - CV)
        if df_trans is not None:
            # קיבוץ חודשי לכל מוצר
            df_trans['date_obj'] = pd.to_datetime(df_trans['date_obj'])
            monthly_demand = df_trans.groupby(['product_id', pd.Grouper(key='date_obj', freq='M')])['quantity'].sum().reset_index()
            
            # חישוב סטיית תקן וממוצע לכל מוצר
            xyz_stats = monthly_demand.groupby('product_id')['quantity'].agg(['mean', 'std']).reset_index()
            xyz_stats['cv'] = xyz_stats['std'] / xyz_stats['mean'] # Coefficient of Variation
            
            # מיזוג חזרה
            df_analysis = df_analysis.merge(xyz_stats[['product_id', 'cv']], on='product_id', how='left')
            
            def get_xyz_class(cv):
                if pd.isna(cv): return 'Z' # חוסר נתונים = חוסר ודאות
                if cv < 0.5: return 'X' # יציב
                elif cv < 1.0: return 'Y' # משתנה
                else: return 'Z' # תנודתי
                
            df_analysis['xyz_class'] = df_analysis['cv'].apply(get_xyz_class)
        else:
            df_analysis['xyz_class'] = 'Z' # ברירת מחדל אם אין טרנזקציות
            
        df_analysis['matrix_class'] = df_analysis['abc_class'] + df_analysis['xyz_class']

    # התראת איכות נתונים
    if missing_cost_count > 0:
        st.warning(f"⚠️ שים לב: ל-{missing_cost_count} מוצרים חסר נתון 'מחיר קנייה' (purchase_price). כתוצאה מכך, ערך המלאי שלהם מוצג כ-0. נא לעדכן את קובץ המוצרים לקבלת תמונה מדויקת.")

    # --- פילטרים ---
    with st.expander("🎯 סינון מתקדם", expanded=False):
        col_f1, col_f2, col_f3 = st.columns(3)
        with col_f1:
            categories = ['הכל'] + sorted(df_analysis['category'].unique().tolist()) if 'category' in df_analysis.columns else ['הכל']
            selected_category = st.selectbox("קטגוריה:", categories)
        with col_f2:
            abc_opts = ['הכל', 'A', 'B', 'C']
            selected_abc = st.selectbox("סיווג ABC:", abc_opts)
        with col_f3:
            xyz_opts = ['הכל', 'X', 'Y', 'Z']
            selected_xyz = st.selectbox("סיווג XYZ:", xyz_opts)

    # סינון
    if selected_category != 'הכל':
        df_analysis = df_analysis[df_analysis['category'] == selected_category]
    if selected_abc != 'הכל':
        df_analysis = df_analysis[df_analysis['abc_class'] == selected_abc]
    if selected_xyz != 'הכל':
        df_analysis = df_analysis[df_analysis['xyz_class'] == selected_xyz]

    st.markdown("---")

    # --- מדדי שרשרת אספקה (Supply Chain KPIs) ---
    # חישובים
    total_inventory_val = df_analysis['inventory_value'].sum()
    total_cogs = df_analysis['total_sales'].sum() * 0.7 # הערכה גסה אם אין נתון מדויק (או להשתמש ברווח גולמי אם יש)
    
    # ימי מלאי (DSI)
    # DSI = (Average Inventory / COGS) * 365
    # נשתמש במלאי נוכחי כקירוב לממוצע
    dsi = (total_inventory_val / total_cogs * 365) if total_cogs > 0 else 0
    
    # גלגול מלאי (Turnover)
    # Turnover = COGS / Average Inventory
    turnover = (total_cogs / total_inventory_val) if total_inventory_val > 0 else 0
    
    # מלאי מת (C items with high stock)
    dead_stock_val = df_analysis[(df_analysis['abc_class'] == 'C') & (df_analysis['stock_balance'] > 0)]['inventory_value'].sum()

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("שווי מלאי כולל", f"₪{total_inventory_val:,.0f}")
    col2.metric("ימי מלאי (DSI)", f"{dsi:.0f} ימים", help="כמה ימים בממוצע לוקח למכור את המלאי")
    col3.metric("גלגול מלאי (Turnover)", f"{turnover:.1f}", help="כמה פעמים בשנה המלאי מתחלף (גבוה = טוב)")
    col4.metric("מלאי איטי (C-Items)", f"₪{dead_stock_val:,.0f}", delta=float(-dead_stock_val), delta_color="inverse", help="שווי המלאי של מוצרים מסוג C (תרומה נמוכה למכירות)")

    st.markdown("---")

    # --- מטריצת ABC-XYZ ---
    st.subheader("📊 מטריצת ניהול מלאי (ABC-XYZ)")
    st.info("המטריצה מחלקת את המוצרים לפי חשיבות כספית (ABC) ויציבות הביקוש (XYZ).")
    
    # הכנת נתונים למטריצה (Heatmap)
    matrix_counts = df_analysis.groupby(['abc_class', 'xyz_class']).size().reset_index(name='count')
    matrix_values = df_analysis.groupby(['abc_class', 'xyz_class'])['inventory_value'].sum().reset_index(name='value')
    
    # יצירת פיבוט לתצוגה
    pivot_counts = matrix_counts.pivot(index='abc_class', columns='xyz_class', values='count').fillna(0)
    pivot_values = matrix_values.pivot(index='abc_class', columns='xyz_class', values='value').fillna(0)
    
    # ויזואליזציה עם Plotly Heatmap
    # אנו רוצים את Y=ABC, X=XYZ
    
    z_data = [[pivot_values.loc[r, c] if c in pivot_values.columns and r in pivot_values.index else 0 
               for c in ['X', 'Y', 'Z']] 
              for r in ['A', 'B', 'C']]
    
    text_data = [[f"{pivot_counts.loc[r, c] if c in pivot_counts.columns and r in pivot_counts.index else 0:.0f} מוצרים<br>₪{val:,.0f}" 
                  for c, val in zip(['X', 'Y', 'Z'], row)] 
                 for r, row in zip(['A', 'B', 'C'], z_data)]

    fig_matrix = go.Figure(data=go.Heatmap(
        z=z_data,
        x=['X (יציב)', 'Y (משתנה)', 'Z (תנודתי)'],
        y=['A (גבוה)', 'B (בינוני)', 'C (נמוך)'],
        text=text_data,
        texttemplate="%{text}",
        colorscale='Mint',
        hoverongaps=False
    ))
    
    fig_matrix.update_layout(
        title="שווי מלאי וכמות מוצרים לפי סיווג",
        xaxis_title="שונות ביקוש (XYZ)",
        yaxis_title="חשיבות כספית (ABC)",
        height=400
    )
    
    st.plotly_chart(fig_matrix, use_container_width=True)

    # --- טבלאות חכמות (Actionable Tables) ---
    c_trap, c_risk = st.columns(2)
    
    with c_trap:
        st.subheader("💸 מלכודות מזומן (Cash Traps)")
        st.caption("מוצרי C (לא חשובים) עם מלאי גבוה שתוקעים כסף.")
        
        traps = df_analysis[
            (df_analysis['abc_class'] == 'C') & 
            (df_analysis['inventory_value'] > 5000) # סף שרירותי, אפשר לשנות
        ].sort_values('inventory_value', ascending=False).head(10)
        
        st.dataframe(
            traps[['product_name', 'stock_balance', 'inventory_value', 'xyz_class']].style.format({
                'inventory_value': '₪{:,.0f}',
                'stock_balance': '{:,.0f}'
            }),
            use_container_width=True,
            hide_index=True
        )

    with c_risk:
        st.subheader("💣 פצצות מתקתקות (Stockout Risk)")
        st.caption("מוצרי A (חשובים מאוד) עם מלאי נמוך מדי.")
        
        # הערכת מלאי נדרש (למשל: ממוצע חודשי)
        # אם אין נתון מדויק, נניח שצריך לפחות 10% מהמכירות השנתיות
        risks = df_analysis[
            (df_analysis['abc_class'] == 'A') & 
            (df_analysis['stock_balance'] < (df_analysis['total_sales'] / 12 / df_analysis['purchase_price']).fillna(0)) 
        ].sort_values('total_sales', ascending=False).head(10)
        
        st.dataframe(
            risks[['product_name', 'stock_balance', 'total_sales', 'xyz_class']].style.format({
                'total_sales': '₪{:,.0f}',
                'stock_balance': '{:,.0f}'
            }),
            use_container_width=True,
            hide_index=True
        )


    # --- טבלת סיווג מפורטת ---
    st.markdown("---")
    st.subheader("📋 פירוט סיווג לכל מוצר (ABC/XYZ)")
    
    with st.expander("הצג טבלה מלאה", expanded=True):
        # בחירת עמודות לתצוגה
        display_cols = ['product_id', 'product_name', 'total_sales', 'stock_balance', 'reorder_point', 'inventory_value', 'abc_class', 'xyz_class', 'matrix_class']
        # מוודא שכל העמודות קיימות
        final_cols = [c for c in display_cols if c in df_analysis.columns]
        
        st.dataframe(
            df_analysis[final_cols].style.format({
                'total_sales': '₪{:,.0f}',
                'stock_balance': '{:,.0f}',
                'reorder_point': '{:,.0f}',
                'inventory_value': '₪{:,.0f}'
            }).background_gradient(subset=['total_sales'], cmap='Greens'),
            use_container_width=True,
            column_config={
                "product_id": "מזהה מוצר",
                "product_name": "שם מוצר",
                "total_sales": "סך מכירות",
                "stock_balance": "יתרת מלאי",
                "reorder_point": "נק' הזמנה (Min Qty)",
                "inventory_value": "ערך מלאי",
                "abc_class": "סיווג ABC",
                "xyz_class": "סיווג XYZ",
                "matrix_class": "שילוב (Matrix)"
            },
            hide_index=True
        )

    st.markdown("---")

    # =========================================================
    # ניתוח פארטו רב-ממדי (Multi-dimensional Pareto)
    # =========================================================
    st.header("📊 ניתוח פארטו רב-ממדי (Dynamic Pareto)")
    st.caption("בחר לפי מה לנתח (מוצר/קטגוריה) ואיזה מדד לבדוק (מכירות/רווח/כמות).")

    # 1. פילטרים לבחירה
    col_p1, col_p2 = st.columns(2)
    
    with col_p1:
        # אופציות למימד (Dimension)
        dim_options = {'שם מוצר': 'product_name', 'קטגוריה': 'category'}
        if 'agent' in df_analysis.columns: dim_options['סוכן'] = 'agent'
        
        selected_dim_label = st.selectbox("📌 נתח לפי:", list(dim_options.keys()), key="pareto_dim")
        selected_dim = dim_options[selected_dim_label]

    with col_p2:
        # אופציות למדד (Metric)
        metric_options = {
            'סכום מכירות': 'total_sales',
            'רווח גולמי': 'total_profit',
            'כמות יחידות': 'total_orders'  # או quantity אם יש
        }
        # התאמה לשמות העמודות בפועל בדאטה פריים
        actual_metric_options = {}
        if 'total_sales' in df_analysis.columns: actual_metric_options['סכום מכירות'] = 'total_sales'
        if 'total_profit' in df_analysis.columns: actual_metric_options['רווח גולמי'] = 'total_profit'
        if 'total_sales' in df_analysis.columns: actual_metric_options['כמות יחידות (כמות שנמכרה)'] = 'total_sales' # fallback if needed, but usually we aggregate quantity
        
        # ננסה למצוא עמודת כמות אמיתית
        qty_col = next((c for c in ['quantity', 'total_qty', 'total_orders'] if c in df_analysis.columns), None)
        if qty_col: actual_metric_options['כמות יחידות'] = qty_col
        
        if 'inventory_value' in df_analysis.columns: actual_metric_options['ערך מלאי'] = 'inventory_value'

        selected_metric_label = st.selectbox("📈 לפי מדד:", list(actual_metric_options.keys()), key="pareto_metric")
        selected_metric = actual_metric_options[selected_metric_label]

    # 2. חישובים ועיבוד הנתונים
    if selected_dim in df_analysis.columns and selected_metric in df_analysis.columns:
        
        # קיבוץ לפי המימד הנבחר
        df_pareto = df_analysis.groupby(selected_dim)[selected_metric].sum().reset_index()
        df_pareto = df_pareto.sort_values(selected_metric, ascending=False)
        
        # חישוב אחוז מצטבר
        total_val = df_pareto[selected_metric].sum()
        df_pareto['percent'] = (df_pareto[selected_metric] / total_val) * 100
        df_pareto['cumulative_percent'] = df_pareto['percent'].cumsum()
        
        # סיווג ABC
        def get_abc_pareto(cum_pct):
            if cum_pct <= 80: return 'A'
            elif cum_pct <= 95: return 'B'
            else: return 'C'
            
        df_pareto['Class'] = df_pareto['cumulative_percent'].apply(get_abc_pareto)
        
        # 3. הצגת נתונים מסכמים
        c_a, c_b, c_c = st.columns(3)
        count_a = len(df_pareto[df_pareto['Class'] == 'A'])
        val_a = df_pareto[df_pareto['Class'] == 'A'][selected_metric].sum()
        
        c_a.metric("סיווג A (החשובים)", f"{count_a} פריטים", f"{(val_a/total_val)*100:.1f}% מהערך")
        c_b.metric("סיווג B (הבינוניים)", f"{len(df_pareto[df_pareto['Class'] == 'B'])} פריטים")
        c_c.metric("סיווג C (הזנב הארוך)", f"{len(df_pareto[df_pareto['Class'] == 'C'])} פריטים")

        # 4. גרף פארטו משולב
        # import plotly.graph_objects as go -> נמחק כי כבר קיים גלובלית
        # from plotly.subplots import make_subplots -> הועבר למעלה

        # ניצור רק את ה-TOP 30 או 50 כדי שהגרף יהיה קריא אם יש המון פריטים
        max_items_chart = 50
        df_chart = df_pareto.head(max_items_chart).copy()
        
        fig_pareto = make_subplots(specs=[[{"secondary_y": True}]])

        # עמודות (Bar) - הערך המוחלט
        fig_pareto.add_trace(
            go.Bar(
                x=df_chart[selected_dim],
                y=df_chart[selected_metric],
                name=selected_metric_label,
                marker_color='#3498db',
                opacity=0.7
            ),
            secondary_y=False
        )

        # קו (Line) - אחוז מצטבר
        fig_pareto.add_trace(
            go.Scatter(
                x=df_chart[selected_dim],
                y=df_chart['cumulative_percent'],
                name='אחוז מצטבר',
                marker_color='#e74c3c',
                mode='lines+markers',
                line=dict(width=3)
            ),
            secondary_y=True
        )

        # עיצוב
        fig_pareto.update_layout(
            title=f"<b>עיקרון הפארטו: {selected_dim_label} לפי {selected_metric_label}</b>",
            xaxis_title=selected_dim_label,
            legend=dict(x=0.5, y=1.1, orientation='h')
        )
        
        fig_pareto.update_yaxes(title_text=selected_metric_label, secondary_y=False)
        fig_pareto.update_yaxes(title_text="אחוז מצטבר (%)", range=[0, 105], secondary_y=True)

        st.plotly_chart(fig_pareto, use_container_width=True)
        
        if len(df_pareto) > max_items_chart:
            st.caption(f"* הגרף מציג את ה-{max_items_chart} המובילים בלבד מתוך {len(df_pareto)}.")

        # 5. טבלה מסכמת
        with st.expander(f"📋 צפה בטבלה המלאה: {selected_dim_label} לפי {selected_metric_label}", expanded=False):
            st.dataframe(
                df_pareto.style.format({
                    selected_metric: '{:,.0f}',
                    'percent': '{:.2f}%',
                    'cumulative_percent': '{:.1f}%'
                }).background_gradient(subset=[selected_metric], cmap='Blues'),
                use_container_width=True,
                column_config={
                    selected_dim: selected_dim_label,
                    selected_metric: selected_metric_label,
                    "percent": "אחוז מסך הכל",
                    "cumulative_percent": "אחוז מצטבר",
                    "Class": "סיווג ABC"
                },
                hide_index=True
            )
            
    else:
        st.warning("הנתונים הנדרשים לניתוח זה אינם זמינים כרגע (חסרה עמודת קטגוריה או מדד כמותי).")

    # הורדת דוח מלא
    st.markdown("---")
    csv_full = df_analysis.to_csv(index=False).encode('utf-8-sig')
    st.download_button(
        "📥 הורד דוח מלאי חכם מלא (ABC-XYZ)",
        data=csv_full,
        file_name="smart_inventory_report.csv",
        mime="text/csv"
    )


# =============================================================================
# דף 4: ניתוח רווחיות (Profitability Analysis) - חדש!
# =============================================================================

def profitability_analysis_page():
    st.title("💰 דוח רווחיות מנהלים (CFO View)")
    st.markdown("### שורה תחתונה: איפה אנחנו מרוויחים ואיפה מפסידים?")

    df = st.session_state.get('df_transactions')

    if df is None:
        st.warning("⚠️ אין נתונים להצגה. נא לטעון קבצים בעמוד הראשי.")
        return

    # --- פילטרים (מינימליסטי) ---
    with st.expander("📅 סינון תקופה", expanded=False):
        years = sorted(df['year'].unique(), reverse=True)
        selected_years = st.multiselect("בחר שנים:", years, default=years)

    # סינון דאטה
    df_filtered = df.copy()
    if selected_years:
        df_filtered = df_filtered[df_filtered['year'].isin(selected_years)]

    if df_filtered.empty:
        st.info("אין נתונים להצגה.")
        return

    # --- חישובים ---
    total_revenue = df_filtered['sales_amount'].sum()
    total_profit = df_filtered['gross_profit'].sum()
    profit_margin = (total_profit / total_revenue * 100) if total_revenue > 0 else 0
    avg_transaction_profit = total_profit / len(df_filtered) if len(df_filtered) > 0 else 0

    # --- 1. מדדי על (KPIs) ---
    st.subheader("📊 מדדים עיקריים")
    kpi1, kpi2, kpi3, kpi4 = st.columns(4)

    kpi1.metric("הכנסות", f"₪{total_revenue:,.0f}")
    kpi2.metric("רווח נקי", f"₪{total_profit:,.0f}", delta=f"{profit_margin:.1f}% רווחיות")
    
    # צבע דינמי לרווחיות
    margin_color = "normal"
    if profit_margin < 20: margin_color = "inverse"
    kpi3.metric("אחוז רווחיות", f"{profit_margin:.1f}%", delta="יעד: 30%" if profit_margin < 30 else None, delta_color=margin_color)
    
    kpi4.metric("רווח ממוצע לעסקה", f"₪{avg_transaction_profit:.0f}")

    st.markdown("---")

    # --- חישובים ברמת מוצר ---
    product_stats = df_filtered.groupby(['product_name']).agg({
        'sales_amount': 'sum',
        'gross_profit': 'sum',
        'quantity': 'sum'
    }).reset_index()
    product_stats['margin_pct'] = (product_stats['gross_profit'] / product_stats['sales_amount'] * 100).fillna(0)

    # --- 2. "איפה הכסף בורח?" (Money Leaks) ---
    loss_makers = product_stats[product_stats['gross_profit'] < 0].sort_values('gross_profit')
    low_margin = product_stats[(product_stats['gross_profit'] > 0) & (product_stats['margin_pct'] < 15) & (product_stats['sales_amount'] > 1000)].sort_values('margin_pct')

    st.subheader("🚨 איפה הכסף בורח?")
    
    col_leak1, col_leak2 = st.columns(2)

    with col_leak1:
        if not loss_makers.empty:
            total_loss = loss_makers['gross_profit'].sum()
            st.error(f"🛑 **לעצור דימום מיידי:** {len(loss_makers)} מוצרים גורמים להפסד של ₪{abs(total_loss):,.0f}!")
            st.dataframe(
                loss_makers[['product_name', 'gross_profit', 'margin_pct']].head(5).style.format({
                    'gross_profit': '₪{:,.0f}',
                    'margin_pct': '{:.1f}%'
                }).background_gradient(subset=['gross_profit'], cmap='Reds_r'),
                use_container_width=True,
                hide_index=True
            )
        else:
            st.success("✅ אין מוצרים מפסידים! כל הכבוד.")

    with col_leak2:
        if not low_margin.empty:
            st.warning(f"⚠️ **לשפר רווחיות:** {len(low_margin)} מוצרים נמכרים הרבה אך ברווח נמוך (מתחת ל-15%).")
            st.dataframe(
                low_margin[['product_name', 'sales_amount', 'margin_pct']].head(5).style.format({
                    'sales_amount': '₪{:,.0f}',
                    'margin_pct': '{:.1f}%'
                }).background_gradient(subset=['margin_pct'], cmap='Oranges'),
                use_container_width=True,
                hide_index=True
            )
        else:
            st.success("✅ כל המוצרים המובילים נמכרים ברווחיות תקינה.")

    st.markdown("---")

    # --- 3. הכוכבים של העסק ---
    st.subheader("⭐ הכוכבים של העסק (Top 5)")
    top_winners = product_stats.sort_values('gross_profit', ascending=False).head(5)
    
    st.dataframe(
        top_winners[['product_name', 'sales_amount', 'gross_profit', 'margin_pct']].style.format({
            'sales_amount': '₪{:,.0f}',
            'gross_profit': '₪{:,.0f}',
            'margin_pct': '{:.1f}%'
        }).background_gradient(subset=['gross_profit'], cmap='Greens'),
        use_container_width=True,
        hide_index=True,
        column_config={
            "product_name": "שם מוצר",
            "sales_amount": "מכירות",
            "gross_profit": "רווח נקי",
            "margin_pct": "% רווחיות"
        }
    )

    # --- 4. תובנה מסכמת (Executive Summary) ---
    st.markdown("### 📝 סיכום מנהלים")
    summary_text = f"העסק סיים את התקופה עם רווח כולל של **₪{total_profit:,.0f}** ({profit_margin:.1f}% מהמחזור). "
    
    if not loss_makers.empty:
        summary_text += f"עם זאת, יש לטפל ב-**{len(loss_makers)} מוצרים מפסידים** שגורעים מהרווח. "
    
    if not low_margin.empty:
        summary_text += f"כמו כן, מומלץ לבחון העלאת מחיר ל-**{len(low_margin)} מוצרים** בעלי רווחיות נמוכה."
        
    st.info(summary_text)

# =============================================================================
# דף 5: מוצרים מהירים/איטיים (Turnover Analysis) - חדש!
# =============================================================================

def turnover_analysis_page():
    st.title("🚀 ניתוח מהירות תנועה")
    df_full = st.session_state.get('df_full')
    if df_full is None:
        st.warning("נא להעלות ולעבד קובץ נתונים בעמוד הראשי.")
        return

    if 'product_velocity' not in df_full.columns:
        st.error("לא ניתן לבצע ניתוח מהירות - חסרים נתונים נדרשים")
        return

    # --- פילטר ---
    if 'category' in df_full.columns:
        categories = ['הכל'] + sorted(df_full['category'].unique().tolist())
        selected_category = st.selectbox("בחר קטגוריה:", categories, key="velocity_category")

        if selected_category != 'הכל':
            df_page = df_full[df_full['category'] == selected_category].copy()
        else:
            df_page = df_full.copy()
    else:
        df_page = df_full.copy()

    st.markdown("---")

    # --- סיכום מהירויות ---
    st.subheader("📊 התפלגות מהירות תנועה")

    velocity_counts = df_page['product_velocity'].value_counts().reset_index()
    velocity_counts.columns = ['מהירות', 'כמות']
    velocity_counts['אחוז'] = (velocity_counts['כמות'] / velocity_counts['כמות'].sum()) * 100

    col1, col2 = st.columns([2, 3])

    with col1:
        st.dataframe(velocity_counts.style.format({
            'כמות': '{:,}',
            'אחוז': '{:.1f}%'
        }), use_container_width=True, hide_index=True)

    with col2:
        fig_pie = px.pie(velocity_counts, names='מהירות', values='כמות',
                         color='מהירות',
                         color_discrete_map={
                             'Fast': '#2ecc71',
                             'Medium': '#3498db',
                             'Slow': '#f39c12',
                             'Dead': '#95a5a6'
                         })
        st.plotly_chart(fig_pie, use_container_width=True)

    st.markdown("---")

    # --- ניתוח מוצרים מהירים ---
    st.subheader("🚀 מוצרים מהירים (Fast Moving)")

    df_fast = df_page[df_page['product_velocity'] == 'Fast'].copy()

    if not df_fast.empty:
        col_fast1, col_fast2, col_fast3 = st.columns(3)

        with col_fast1:
            st.metric("מספר מוצרים", f"{len(df_fast):,}")
        with col_fast2:
            if 'total_sales' in df_fast.columns:
                st.metric("סה\"כ מכירות", f"{df_fast['total_sales'].sum():,.0f}")
        with col_fast3:
            if 'inventory_value' in df_fast.columns:
                st.metric("ערך מלאי", f"₪{df_fast['inventory_value'].sum():,.0f}")

        # טבלה
        display_cols = ['product_id', 'product_name', 'total_sales', 'stock_balance',
                        'stock_status', 'category']
        display_cols = [col for col in display_cols if col in df_fast.columns]

        st.dataframe(df_fast.nlargest(20, 'total_sales')[display_cols], use_container_width=True)
    else:
        st.info("לא נמצאו מוצרים מהירים")

    st.markdown("---")

    # --- ניתוח מוצרים איטיים ---
    st.subheader("🐌 מוצרים איטיים (Slow Moving)")

    df_slow = df_page[df_page['product_velocity'] == 'Slow'].copy()

    if not df_slow.empty:
        col_slow1, col_slow2, col_slow3 = st.columns(3)

        with col_slow1:
            st.metric("מספר מוצרים", f"{len(df_slow):,}")
        with col_slow2:
            if 'total_sales' in df_slow.columns:
                st.metric("סה\"כ מכירות", f"{df_slow['total_sales'].sum():,.0f}")
        with col_slow3:
            if 'inventory_value' in df_slow.columns:
                st.metric("ערך מלאי קפוא", f"₪{df_slow['inventory_value'].sum():,.0f}")

        # טבלה
        display_cols = ['product_id', 'product_name', 'total_sales', 'stock_balance',
                        'inventory_value', 'category']
        display_cols = [col for col in display_cols if col in df_slow.columns]

        st.dataframe(df_slow.head(20)[display_cols], use_container_width=True)

        st.warning("⚠️ שקול להפחית הזמנות או לקדם מבצעים למוצרים אלו")
    else:
        st.info("לא נמצאו מוצרים איטיים")

    st.markdown("---")

    # --- מלאי מת ---
    st.subheader("💀 מלאי מת (Dead Stock)")

    df_dead = df_page[df_page['product_velocity'] == 'Dead'].copy()

    if not df_dead.empty:
        col_dead1, col_dead2 = st.columns(2)

        with col_dead1:
            st.metric("מספר מוצרים", f"{len(df_dead):,}")
        with col_dead2:
            if 'inventory_value' in df_dead.columns:
                dead_value = df_dead['inventory_value'].sum()
                st.metric("ערך מלאי קפוא", f"₪{dead_value:,.0f}")

        # טבלה
        display_cols = ['product_id', 'product_name', 'stock_balance',
                        'purchase_price', 'inventory_value', 'category']
        display_cols = [col for col in display_cols if col in df_dead.columns]

        st.dataframe(df_dead.head(30)[display_cols], use_container_width=True)

        st.error("🚨 המלצה: שקול לטפל במוצרים אלו - מבצע, פינוי, או הפסקת הזמנה")
    else:
        st.success("✅ לא נמצא מלאי מת!")


# =============================================================================
# דף 6: צ'אט AI (AI Chat)
# =============================================================================

def ai_chat_page():
    st.title("💬 צ'אט AI - שאל שאלות על הנתונים")
    # העדפה לנתונים הגולמיים (עסקאות) כי הם מכילים תאריכים ופירוט מלא
    df_context = st.session_state.get('df_transactions')
    if df_context is None:
        df_context = st.session_state.get('df_full')

    if df_context is None:
        st.warning("נא להעלות ולעבד קובץ נתונים בעמוד הראשי.")
        return

    st.info("""
    💡 **דוגמאות לשאלות:**
    - מהם 10 המוצרים הנמכרים ביותר?
    - כמה מוצרים במלאי נמוך?
    - מה הקטגוריה עם הכי הרבה מכירות?
    - תראה לי מוצרים שאזלו מהמלאי
    - מהו ערך המלאי הכולל?
    """)

    # אתחול היסטוריית צ'אט
    if 'chat_history' not in st.session_state:
        st.session_state.chat_history = []

    # קבלת הסוכן
    agent = get_agent_for_data(df_context)

    if agent is None:
        st.error("לא ניתן ליצור סוכן AI")
        return

    # הצגת היסטוריה
    for message in st.session_state.chat_history:
        if message['role'] == 'user':
            with st.chat_message("user"):
                st.write(message['content'])
        else:
            with st.chat_message("assistant"):
                st.write(message['content'])

    # קלט משתמש
    user_input = st.chat_input("שאל שאלה על הנתונים...")

    if user_input:
        # הוספת שאלת המשתמש
        st.session_state.chat_history.append({'role': 'user', 'content': user_input})

        with st.chat_message("user"):
            st.write(user_input)

        # קבלת תשובה מהסוכן
        with st.chat_message("assistant"):
            # ניסיון לייבא את הקולבק הוויזואלי של LangChain
            st_callback = None
            try:
                from langchain_community.callbacks import StreamlitCallbackHandler
                # expand_new_thoughts=False כדי שלא יתפוס את כל המסך
                st_callback = StreamlitCallbackHandler(st.container(), expand_new_thoughts=False)
            except ImportError:
                pass

            try:
                if st_callback:
                     response = agent.invoke(user_input, config={"callbacks": [st_callback]})
                else:
                     with st.spinner("🤖 ה-AI מנתח את הנתונים..."):
                         response = agent.invoke(user_input)

                # נסה למצוא את התשובה הסופית
                if isinstance(response, dict):
                    if 'output' in response:
                        answer = response['output']
                    elif 'result' in response:
                        answer = response['result']
                    else:
                        answer = str(response)
                else:
                    answer = str(response)

                st.write(answer)
                st.session_state.chat_history.append({'role': 'assistant', 'content': answer})

            except Exception as e:
                error_msg = f"מצטער, נתקלתי בשגיאה: {str(e)}"
                st.error(error_msg)
                st.session_state.chat_history.append({'role': 'assistant', 'content': error_msg})

    # כפתור לניקוי היסטוריה
    if st.button("🗑️ נקה היסטוריה"):
        st.session_state.chat_history = []
        st.rerun()


# =============================================================================
# דף 7: תובנות (Insights)
# =============================================================================

def insights_page():
    st.title("💡 תובנות אוטומטיות")
    df_full = st.session_state.get('df_full')

    if df_full is None:
        st.warning("נא להעלות ולעבד קובץ נתונים בעמוד הראשי.")
        return

    st.write("המערכת מנתחת את הנתונים ומייצרת תובנות אוטומטיות...")

    insights = []

    # 1. תובנות מלאי
    if 'stock_status' in df_full.columns:
        out_of_stock = (df_full['stock_status'] == 'אזל מהמלאי').sum()
        low_stock = (df_full['stock_status'] == 'נמוך').sum()

        if out_of_stock > 0:
            insights.append({
                'type': 'critical',
                'icon': '🚨',
                'title': 'מוצרים שאזלו מהמלאי',
                'message': f'זיהינו {out_of_stock:,} מוצרים שאזלו מהמלאי - דורש טיפול מיידי!',
                'action': 'עבור לדף "ניתוח מלאי" לפרטים'
            })

        if low_stock > 0:
            insights.append({
                'type': 'warning',
                'icon': '⚠️',
                'title': 'מלאי נמוך',
                'message': f'{low_stock:,} מוצרים במלאי נמוך - שקול הזמנה בקרוב',
                'action': 'בדוק רשימת הזמנות מומלצות'
            })

    # 2. תובנות מכירות
    if 'sales_growth_rate' in df_full.columns:
        high_growth = df_full[df_full['sales_growth_rate'] > 50]
        declining = df_full[df_full['sales_growth_rate'] < -30]

        if len(high_growth) > 0:
            top_growing = high_growth.nlargest(1, 'sales_growth_rate').iloc[0]
            insights.append({
                'type': 'success',
                'icon': '📈',
                'title': 'מוצר בצמיחה מהירה',
                'message': f'המוצר "{top_growing["product_name"]}" צומח ב-{top_growing["sales_growth_rate"]:.0f}%!',
                'action': 'וודא מלאי מספיק למוצר זה'
            })

        if len(declining) > 0:
            top_declining = declining.nsmallest(1, 'sales_growth_rate').iloc[0]
            insights.append({
                'type': 'warning',
                'icon': '📉',
                'title': 'מוצר בירידה',
                'message': f'המוצר "{top_declining["product_name"]}" יורד ב-{abs(top_declining["sales_growth_rate"]):.0f}%',
                'action': 'שקול מבצע או הפחתת הזמנות'
            })

    # 3. תובנות רווחיות
    if 'inventory_value' in df_full.columns:
        total_value = df_full['inventory_value'].sum()
        if total_value > 1000000:
            insights.append({
                'type': 'info',
                'icon': '💰',
                'title': 'ערך מלאי גבוה',
                'message': f'ערך המלאי הכולל: ₪{total_value:,.0f}',
                'action': 'שקול אופטימיזציה למלאי איטי'
            })

    # 4. תובנות מהירות תנועה
    if 'product_velocity' in df_full.columns:
        dead_stock = (df_full['product_velocity'] == 'Dead').sum()
        if dead_stock > 0:
            insights.append({
                'type': 'warning',
                'icon': '💀',
                'title': 'מלאי מת',
                'message': f'זוהו {dead_stock:,} מוצרים ללא מכירות',
                'action': 'עבור לדף "מוצרים מהירים/איטיים" לטיפול'
            })

    # 5. תובנות קטגוריות
    if 'category' in df_full.columns and 'total_sales' in df_full.columns:
        category_sales = df_full.groupby('category')['total_sales'].sum().sort_values(ascending=False)
        top_category = category_sales.index[0]
        top_sales = category_sales.iloc[0]

        insights.append({
            'type': 'success',
            'icon': '🏆',
            'title': 'קטגוריה מובילה',
            'message': f'הקטגוריה "{top_category}" מובילה עם {top_sales:,.0f} מכירות',
            'action': 'התמקד בקטגוריה זו'
        })

    # הצגת התובנות
    if insights:
        for insight in insights:
            if insight['type'] == 'critical':
                alert_type = 'error'
            elif insight['type'] == 'warning':
                alert_type = 'warning'
            elif insight['type'] == 'success':
                alert_type = 'success'
            else:
                alert_type = 'info'

            with st.container():
                st.markdown(f"### {insight['icon']} {insight['title']}")

                if alert_type == 'error':
                    st.error(insight['message'])
                elif alert_type == 'warning':
                    st.warning(insight['message'])
                elif alert_type == 'success':
                    st.success(insight['message'])
                else:
                    st.info(insight['message'])

                st.caption(f"💡 **המלצה:** {insight['action']}")
                st.markdown("---")
    else:
        st.info("לא נמצאו תובנות מיוחדות - הכל נראה תקין! ✅")


# =============================================================================
# דף 8: המלצות מלאי (Recommendations)
# =============================================================================
import streamlit as st
import numpy as np
import pandas as pd


# שים לב: הקובץ הזה צריך להיות page_functions.py
# זוהי רק הפונקציה *האחת* שצריך להחליף בתוכו

def recommendations_page_smart():
    """
    דף המלצות מלאי חכם - גרסה 10 (מודל 4 מרכיבים):
    - 40% מכירות (כוח): מנורמל לאחוזון 90%.
    - 25% צמיחה (מומנטום): רגרסיה לינארית.
    - 20% יציבות (סיכון תנודתיות): אחוז השנים עם מכירות.
    - 15% פיזור (סיכון ריכוזיות): מודל היברידי (עונש <=3, תגמול >3).
    """
    st.title("🎯 דשבורד חכם לניהול מלאי")

    df = st.session_state.get('df_full')

    if df is None:
        st.warning("נא להעלות ולעבד קובץ נתונים בעמוד הראשי.")
        return

    # =========================================================================
    # בדיקת קיום עמודות נדרשות
    # =========================================================================

    base_cols = [
        'stock_balance', 'purchase_price', 'reorder_point', 'total_sales',
        'inventory_value', 'stock_status', 'product_velocity', 'product_name',
        'category', 'avg_monthly_sales', 'num_customers'
    ]
    sales_year_cols = [f'sales_{y}' for y in [2021, 2022, 2023, 2024, 2025]]
    available_sales_cols = [col for col in sales_year_cols if col in df.columns]

    required_cols = base_cols + available_sales_cols
    missing_cols = [col for col in required_cols if col not in df.columns]

    if missing_cols:
        st.error(f"שגיאה קריטית: עמודות נדרשות חסרות: {', '.join(missing_cols)}")
        st.info("אנא ודא שפונקציית מיפוי העמודות ו-data_handler.py פועלים כראוי.")
        return

    # =========================================================================
    # חישובים מקדימים (סטטיים)
    # =========================================================================

    total_inventory_value = df['inventory_value'].sum()

    if 'recommended_order_qty' in df.columns:
        orders_df = df[df['recommended_order_qty'] > 0].copy()
        urgent_order_count = len(orders_df)
        urgent_order_cost = (orders_df['recommended_order_qty'] * orders_df['purchase_price']).sum()
    else:
        urgent_order_count = 0
        urgent_order_cost = 0

    dead_stock_df = df[df['product_velocity'] == 'Dead'].copy()
    dead_stock_value = dead_stock_df['inventory_value'].sum()

    critical_stock_out_df = df[
        (df['stock_status'] == 'אזל מהמלאי') &
        (df['product_velocity'].isin(['Fast', 'Medium']))
        ].copy()
    critical_stock_out_count = len(critical_stock_out_df)

    # =========================================================================
    # חלק 0: 🎯 תמונת מצב ניהולית (KPIs)
    # =========================================================================
    st.header("📈 תמונת מצב ניהולית")
    col1, col2, col3 = st.columns(3)
    col1.metric("ערך מלאי נוכחי", f"₪{total_inventory_value:,.0f}")
    col2.metric("מוצרים בחוסר קריטי", f"{critical_stock_out_count} מוצרים", help="מוצרים מהירים/בינוניים שאזלו מהמלאי.")
    col3.metric("כסף 'תקוע' (מלאי מת)", f"₪{dead_stock_value:,.0f}", help="ערך המלאי של מוצרים שהוגדרו כ-'Dead'.")

    if urgent_order_count > 0:
        st.warning(
            f"🚨 קריאה לפעולה: זוהו {urgent_order_count} הזמנות דחופות (לפי 'recommended_order_qty') בעלות כוללת של ₪{urgent_order_cost:,.0f}")
    else:
        st.success("✅ מצב הזמנות תקין. אין צורך בהזמנות דחופות.")

    st.markdown("---")

    # =========================================================================
    # חלק 1: 🏆 ניתוח אסטרטגי (עם מדיניות מלאי דינמית)
    # =========================================================================
    st.header("🏆 ניתוח אסטרטגי: אילו מוצרים כדאי להחזיק במלאי?")

    # --- שלב 1: פילטר שנים ---
    st.subheader("שלב 1: בחר את טווח השנים לניתוח")

    available_years_int = [int(col.split('_')[1]) for col in available_sales_cols]

    selected_years_int = st.multiselect(
        "בחר את השנים הרלוונטיות:",
        options=sorted(available_years_int),
        default=sorted(available_years_int)
    )

    if not selected_years_int:
        st.error("אנא בחר לפחות שנה אחת לניתוח.")
    else:
        df_strategic = df[df['total_sales'] > 0].copy()

        # --- חישובים דינמיים ---
        selected_sales_cols = [f'sales_{y}' for y in selected_years_int]
        df_strategic['dynamic_total_sales'] = df_strategic[selected_sales_cols].sum(axis=1)

        # --- פונקציות עזר לחישוב ציונים ---

        # 1. פונקציית צמיחה (רגרסיה) - (25 נק')
        def calculate_trend_slope(row, years, sales_cols):
            try:
                sorted_indices = np.argsort(years)
                x_values = np.array(years)[sorted_indices]
                y_values = row[sales_cols].values.astype(float)[sorted_indices]
            except Exception:
                return 0.0
            if len(y_values) < 2: return 0.0
            y_mean = np.mean(y_values)
            if y_mean == 0: return 0.0  # מונע חלוקה באפס

            try:
                absolute_slope = np.polyfit(x_values, y_values, 1)[0]
                relative_slope = (absolute_slope / y_mean) * 100
                if not np.isfinite(relative_slope): return 0.0
                return relative_slope
            except (np.linalg.LinAlgError, TypeError, ValueError):
                return 0.0

        # 2. פונקציית יציבות (שנים עם מכירות) - (20 נק')
        def calculate_stability_score(row, sales_cols):
            y_values = row[sales_cols].values.astype(float)
            if len(y_values) == 0: return 0
            years_with_sales = np.sum(y_values > 0)
            max_years = len(y_values)
            # ציון יחסי * 20 נקודות
            stability_score = (years_with_sales / max_years) * 20
            return stability_score

        # 3. פונקציית פיזור לקוחות (מודל היברידי) - (15 נק')
        def calculate_customer_score(num_customers, reference_customers, safety_threshold=3):
            # חוק 1: עונש על סיכון
            if num_customers <= safety_threshold:
                return 0

            # חוק 2: תגמול הוגן
            if reference_customers == 0: return 0  # הגנה מחלוקה באפס

            score = (num_customers / reference_customers) * 15
            return min(score, 15)  # חסימה במקסימום 15 נקודות

        # --- סוף פונקציות עזר ---

        # ==========================================================
        # --- חישוב ציון כדאיות דינמי (40 / 25 / 20 / 15) ---
        # ==========================================================

        # 1. מרכיב המכירות (כוח - 40 נקודות)
        # רף עלית: אחוזון 90%
        reference_sales = df_strategic['dynamic_total_sales'].quantile(0.90)
        if reference_sales < 1: reference_sales = df_strategic['dynamic_total_sales'].median()
        if reference_sales == 0: reference_sales = 1

        df_strategic['sales_component'] = (
            (df_strategic['dynamic_total_sales'] / reference_sales * 40).clip(upper=40)  # 40 נק'
        ).fillna(0)

        # 2. מרכיב הצמיחה (מומנטום - 25 נקודות)
        if len(selected_years_int) >= 2:
            df_strategic['dynamic_growth_rate'] = df_strategic.apply(
                calculate_trend_slope,
                args=(selected_years_int, selected_sales_cols),
                axis=1
            )
        else:
            df_strategic['dynamic_growth_rate'] = 0

        df_strategic['growth_component'] = (
            ((df_strategic['dynamic_growth_rate'] + 50) / 150 * 25).clip(0, 25)  # 25 נק'
        ).fillna(0)

        # 3. מרכיב היציבות (סיכון תנודתיות - 20 נקודות)
        df_strategic['stability_component'] = df_strategic.apply(
            calculate_stability_score,
            args=(selected_sales_cols,),
            axis=1
        )

        # 4. מרכיב הלקוחות (סיכון ריכוזיות - 15 נקודות)
        df_strategic['num_customers'] = pd.to_numeric(df_strategic['num_customers'], errors='coerce').fillna(0)

        # הגדרת רצפת ביטחון
        customer_safety_threshold = 3

        # חישוב רף הזהב (אחוזון 80%) - *רק* על מוצרים שעברו את רצפת הביטחון
        eligible_customers = df_strategic[df_strategic['num_customers'] > customer_safety_threshold]['num_customers']
        if not eligible_customers.empty:
            reference_customers = eligible_customers.quantile(0.80)
        else:
            reference_customers = 0

        if reference_customers < 1: reference_customers = 1  # מניעת חלוקה באפס

        # החלת הפונקציה ההיברידית
        df_strategic['customer_component'] = df_strategic['num_customers'].apply(
            lambda x: calculate_customer_score(
                x,
                reference_customers,
                customer_safety_threshold
            )
        )

        # 5. חישוב הציון המשוקלל החדש
        df_strategic['worthiness_score'] = (
                df_strategic['sales_component'] +
                df_strategic['growth_component'] +
                df_strategic['stability_component'] +
                df_strategic['customer_component']
        ).round(1)

        # ==========================================================
        # --- סוף בלוק חישוב הציון ---
        # ==========================================================

        # --- שלב 2: הגדרת מדיניות מלאי ---
        st.subheader("שלב 2: קבע מדיניות מלאי (כיסוי בחודשים)")
        st.write("קבע כמה חודשי מכירות להחזיק לכל רמת מוצר. הציון מחושב דינמית על בסיס השנים שבחרת.")

        col_tier1, col_tier2, col_tier3 = st.columns(3)
        tier_a_months = col_tier1.number_input("כיסוי ל'כוכבים' (ציון 75+)", min_value=0.5, max_value=12.0, value=3.0,
                                               step=0.5)
        tier_b_months = col_tier2.number_input("כיסוי ל'יציבים' (ציון 50-74)", min_value=0.5, max_value=12.0, value=2.0,
                                               step=0.5)
        tier_c_months = col_tier3.number_input("כיסוי ל'שאר' (ציון < 50)", min_value=0.5, max_value=12.0, value=1.5,
                                               step=0.5)

        conditions = [
            df_strategic['worthiness_score'] >= 75,
            df_strategic['worthiness_score'] >= 50
        ]
        choices = [tier_a_months, tier_b_months]

        df_strategic['dynamic_recommended_coverage'] = np.select(conditions, choices, default=tier_c_months)

        df_strategic['dynamic_recommended_qty'] = (
                df_strategic['dynamic_recommended_coverage'] * df_strategic['avg_monthly_sales']
        ).round(0).astype(int)

        df_strategic_sorted = df_strategic.sort_values('worthiness_score', ascending=False)

        # --- שלב 3: סינון לפי רף ציון ---
        st.subheader("שלב 3: סנן לפי 'ציון כדאיות'")
        min_score = st.slider(
            "הצג רק מוצרים עם ציון גבוה מ:", 0, 100, 50, 5
        )

        df_display_strategic = df_strategic_sorted[df_strategic_sorted['worthiness_score'] >= min_score]

        st.subheader(f"רשימת מוצרי ליבה ({len(df_display_strategic)} מוצרים העונים לקריטריונים)")

        # --- פונקציית עזר לעיצוב צבעים ---
        def style_velocity(v):
            color = 'black'
            if v == 'Fast':
                bgcolor, color = '#d4edda', '#155724'
            elif v == 'Medium':
                bgcolor, color = '#fff3cd', '#856404'
            elif v == 'Slow':
                bgcolor, color = '#f8d7da', '#721c24'
            else:
                bgcolor, color = '#fdfdfe', '#6c757d'
            return f'background-color: {bgcolor}; color: {color}; border: 1px solid {color}; border-radius: 5px; padding: 5px; text-align: center; font-weight: bold;'

        # --- עמודות להצגה (כולל המרכיבים החדשים) ---
        display_cols_strategic = [
            'product_name', 'category', 'worthiness_score',
            'dynamic_total_sales', 'num_customers', 'dynamic_growth_rate',
            'stability_component',  # <-- עמודה חדשה
            'customer_component',  # <-- עמודה חדשה
            'dynamic_recommended_coverage', 'dynamic_recommended_qty',
            'stock_balance', 'product_velocity'
        ]

        growth_col_label = f"מגמה שנתית ממוצעת"
        if len(selected_years_int) < 2:
            growth_col_label = "מגמה (נדרשות 2+ שנים)"

        # תוויות לעמודות (כולל המרכיבים החדשים)
        column_labels = {
            "product_name": "שם מוצר",
            "category": "קטגוריה",
            "worthiness_score": "ציון כדאיות ⭐",
            "dynamic_total_sales": f"סה\"כ מכירות ({min(selected_years_int)}-{max(selected_years_int)})",
            "num_customers": "סה\"כ לקוחות",
            "dynamic_growth_rate": growth_col_label,
            "stability_component": "ציון יציבות",  # <-- תווית חדשה
            "customer_component": "ציון פיזור",  # <-- תווית חדשה
            "dynamic_recommended_coverage": "כיסוי מומלץ (חודשים)",
            "dynamic_recommended_qty": "כמות מומלצת להחזקה",
            "stock_balance": "יתרה נוכחית",
            "product_velocity": "מהירות מוצר"
        }

        display_cols_final = [col for col in display_cols_strategic if col in df_display_strategic]
        df_to_display = df_display_strategic[display_cols_final].rename(columns=column_labels)

        # --- הצגת הטבלה המעוצבת ---
        styled_df = df_to_display.style \
            .format({
            column_labels['worthiness_score']: '{:.1f}',
            column_labels['dynamic_growth_rate']: '{:+.1f}%',
            column_labels['dynamic_total_sales']: '{:,.0f}',
            column_labels['num_customers']: '{:,.0f}',
            column_labels['stability_component']: '{:.1f}/20',  # <-- עיצוב חדש
            column_labels['customer_component']: '{:.1f}/15',  # <-- עיצוב חדש
            column_labels['stock_balance']: '{:,.0f} יח\'',
            column_labels['dynamic_recommended_coverage']: '{:.1f} חודשים',
            column_labels['dynamic_recommended_qty']: '{:,.0f} יח\''
        }) \
            .background_gradient(subset=[column_labels['worthiness_score']], cmap='RdYlGn', vmin=0, vmax=100) \
            .background_gradient(subset=[column_labels['dynamic_growth_rate']], cmap='RdYlGn', vmin=-50, vmax=50) \
            .background_gradient(subset=[column_labels['stability_component']], cmap='Greens', vmin=0, vmax=20) \
            .background_gradient(subset=[column_labels['customer_component']], cmap='Blues', vmin=0, vmax=15) \
            .background_gradient(subset=[column_labels['dynamic_recommended_qty']], cmap='Blues') \
            .apply(lambda x: [style_velocity(v) for v in x], subset=[column_labels['product_velocity']])

        st.dataframe(styled_df, use_container_width=True, height=600)

    st.markdown("---")

    # =========================================================================
    # חלק 2: 📦 ניהול סיכונים
    # =========================================================================
    st.header("📦 ניהול סיכונים: זיהוי מלאי מת וחוסרים קריטיים")

    col_risk_1, col_risk_2 = st.columns(2)

    with col_risk_1:
        st.subheader(f"💀 מלאי מת לטיפול ({len(dead_stock_df)} פריטים)")
        st.write(f"מוצרים ש-data_handler סיווג כ-'Dead'. **ערך כולל: ₪{dead_stock_value:,.0f}**")

        display_cols_dead = ['product_name', 'category', 'stock_balance', 'inventory_value']

        st.dataframe(dead_stock_df.sort_values('inventory_value', ascending=False)[display_cols_dead].head(20).style \
                     .format({'inventory_value': '₪{:,.0f}'}) \
                     .background_gradient(subset=['inventory_value'], cmap='Reds'),
                     use_container_width=True, height=400)

    with col_risk_2:
        st.subheader(f"💸 חוסרים קריטיים ({critical_stock_out_count} פריטים)")
        st.write("מוצרים מהירים/בינוניים שאזלו מהמלאי (הפסד מכירות פוטנציאלי).")

        display_cols_critical = ['product_name', 'category', 'total_sales', 'reorder_point']

        st.dataframe(
            critical_stock_out_df.sort_values('total_sales', ascending=False)[display_cols_critical].head(20).style \
                .background_gradient(subset=['total_sales'], cmap='Greens'),
            use_container_width=True, height=400)

# =============================================================================
# דף 9: חיזוי ביקוש (Forecasting) - מעודכן!
# =============================================================================

def run_model_tournament(df_history, forecast_months):
    """
    מריץ תחרות בין מודלים (Prophet vs Holt-Winters)
    מחזיר: שם המודל המנצח, התחזית, והשגיאה (MAE)
    """
    # הכנת נתונים
    df = df_history.copy()
    df = df.sort_values('ds')
    
    # פיצול ל-Train/Test (רק אם יש מספיק נתונים)
    if len(df) >= 12:
        test_size = 3
        train = df.iloc[:-test_size]
        test = df.iloc[-test_size:]
    else:
        # אם אין מספיק נתונים, אי אפשר באמת לבדוק, נלך על Prophet כברירת מחדל
        train = df
        test = pd.DataFrame()

    errors = {}

    # --- מודל 1: Prophet ---
    try:
        m_prophet = Prophet(yearly_seasonality=True, weekly_seasonality=False, daily_seasonality=False, seasonality_mode='multiplicative')
        with suppress_stdout_stderr():
            m_prophet.fit(train)
        
        if not test.empty:
            future_test = test[['ds']].copy()
            forecast_test = m_prophet.predict(future_test)
            
            # חישוב WMAPE (יותר יציב מ-MAPE למלאי)
            y_true = test['y'].values
            y_pred = forecast_test['yhat'].values
            # מונע חלוקה באפס
            total_actual = np.sum(y_true)
            if total_actual > 0:
                wmape_prophet = np.sum(np.abs(y_true - y_pred)) / total_actual
            else:
                wmape_prophet = float('inf')
                
            errors['Prophet'] = wmape_prophet
        else:
            errors['Prophet'] = 0
    except:
        errors['Prophet'] = float('inf')

    # --- מודל 2: Holt-Winters (Exponential Smoothing) ---
    if HAS_STATSMODELS and len(train) >= 4:
        try:
            # HW דורש אינדקס תאריך עם תדירות
            ts_train = train.set_index('ds')['y']
            ts_train.index = pd.DatetimeIndex(ts_train.index).to_period('M')
            
            model_hw = ExponentialSmoothing(ts_train, seasonal_periods=12, trend='add', seasonal='add', damped_trend=True).fit()
            
            if not test.empty:
                pred_hw = model_hw.forecast(len(test))
                
                # חישוב WMAPE
                y_true = test['y'].values
                y_pred = pred_hw.values
                total_actual = np.sum(y_true)
                if total_actual > 0:
                    wmape_hw = np.sum(np.abs(y_true - y_pred)) / total_actual
                else:
                    wmape_hw = float('inf')

                errors['Holt-Winters'] = wmape_hw
            else:
                errors['Holt-Winters'] = 0
        except:
            errors['Holt-Winters'] = float('inf')
    else:
        errors['Holt-Winters'] = float('inf')

    # בחירת המנצח
    winner = min(errors, key=errors.get)
    
    # אימון מחדש על כל הדאטה וחיזוי עתידי
    final_forecast = None
    
    if winner == 'Prophet':
        m_final = Prophet(yearly_seasonality=True, weekly_seasonality=False, daily_seasonality=False, seasonality_mode='multiplicative')
        with suppress_stdout_stderr():
            m_final.fit(df)
        future = m_final.make_future_dataframe(periods=forecast_months, freq='M')
        final_forecast = m_final.predict(future)
    
    elif winner == 'Holt-Winters':
        ts_full = df.set_index('ds')['y']
        ts_full.index = pd.DatetimeIndex(ts_full.index).to_period('M')
        m_final = ExponentialSmoothing(ts_full, seasonal_periods=12, trend='add', seasonal='add', damped_trend=True).fit()
        
        # יצירת תחזית בפורמט אחיד (כמו Prophet)
        future_dates = [df['ds'].max() + pd.DateOffset(months=i) for i in range(1, forecast_months + 1)]
        pred_values = m_final.forecast(forecast_months)
        
        # בניית DataFrame בפורמט Prophet
        future_df = pd.DataFrame({'ds': future_dates, 'yhat': pred_values.values})
        # הוספת ההיסטוריה
        history_df = df.rename(columns={'y': 'yhat'}) # בערך...
        history_df['yhat_lower'] = history_df['yhat']
        history_df['yhat_upper'] = history_df['yhat']
        
        # חיבור (זה קצת טריקי כי HW לא נותן היסטוריה באותו פורמט, אבל נסתדר עם התחזית)
        # לצורך הגרף, נחזיר את התחזית העתידית + ההיסטוריה המקורית בנפרד
        # אבל הפונקציה מצפה לפורמט Prophet. נבנה אותו.
        
        final_forecast = pd.DataFrame()
        final_forecast['ds'] = pd.concat([df['ds'], pd.Series(future_dates)])
        final_forecast['yhat'] = pd.concat([df['y'], pd.Series(pred_values.values)])
        # HW לא נותן רווח סמך בקלות, נשים NaN או נעתיק
        final_forecast['yhat_lower'] = final_forecast['yhat'] * 0.9
        final_forecast['yhat_upper'] = final_forecast['yhat'] * 1.1

    return winner, final_forecast, errors[winner], m_final


def forecasting_page():
    st.title("🔮 חיזוי ביקוש עתידי")
    df_full = st.session_state.get('df_full')
    df_trans = st.session_state.get('df_transactions')

    if df_full is None or df_trans is None:
        st.warning("נא להעלות ולעבד קובץ נתונים בעמוד הראשי.")
        return

    st.info("חיזוי מבוסס על נתוני מכירות היסטוריים באמצעות מודל Prophet של Facebook")

    # בחירת מצב חיזוי
    st.header("🎯 בחר סוג חיזוי")

    forecast_mode = st.radio(
        "מה תרצה לחזות?",
        ["מוצר בודד", "כל המוצרים (המלצות מלאי)"],
        horizontal=True
    )

    if forecast_mode == "מוצר בודד":
        # --- חיזוי מוצר בודד ---
        forecast_single_product(df_full, df_trans)
    else:
        # --- חיזוי כל המוצרים והמלצות ---
        forecast_all_products(df_full, df_trans)


def forecast_single_product(df_full, df_trans):
    """חיזוי למוצר בודד על בסיס היסטוריה מלאה"""
    st.subheader("🎯 בחר מוצר לחיזוי")

    # סינון מוצרים עם מכירות
    if 'total_sales' in df_full.columns:
        active_products = df_full[df_full['total_sales'] > 100].copy()

        if active_products.empty:
            st.warning("לא נמצאו מוצרים עם מספיק נתוני מכירות לחיזוי")
            return

        product_options = dict(zip(
            active_products['product_name'] + " (" + active_products['product_id'] + ")",
            active_products['product_id']
        ))

        selected_product_display = st.selectbox(
            "בחר מוצר:",
            list(product_options.keys())
        )

        selected_product_id = product_options[selected_product_display]

        # אפשרויות חיזוי
        col1, col2 = st.columns(2)
        with col1:
            forecast_months = st.slider("חודשים לחיזוי:", 1, 12, 6)
        with col2:
            show_components = st.checkbox("הצג רכיבי מודל", value=False)

        if st.button("🚀 בצע חיזוי"):
            with st.spinner("מבצע חיזוי..."):
                try:
                    # 1. שליפת היסטוריה מלאה מהטרנזקציות
                    product_history = df_trans[df_trans['product_id'] == selected_product_id].copy()
                    
                    if product_history.empty:
                        st.error("לא נמצאה היסטוריית מכירות למוצר זה.")
                        return

                    # 2. קיבוץ חודשי (Resampling)
                    # מוודאים שיש עמודת תאריך תקינה
                    product_history['date_obj'] = pd.to_datetime(product_history['date_obj'])
                    monthly_sales = product_history.set_index('date_obj').resample('M')['quantity'].sum().reset_index()
                    
                    # ניקוי והכנה ל-Prophet
                    df_prophet = monthly_sales.rename(columns={'date_obj': 'ds', 'quantity': 'y'})
                    
                    # הסרת חודשים ללא מכירות (אופציונלי - תלוי במוצר, כאן נשאיר 0 אם זה הגיוני, אבל Prophet מעדיף רצף)
                    # במקרה הזה נשאיר את ה-0 כי זה מידע חשוב (לא מכרו כלום)
                    
                    if len(df_prophet) < 6: # מינימום נתונים
                        st.error("אין מספיק נתונים היסטוריים לחיזוי אמין (נדרשים לפחות 6 חודשי פעילות).")
                        return

                    # הרצת הטורניר
                    winner_model, forecast, error_score, model_obj = run_model_tournament(df_prophet, forecast_months)

                    # הצגת גרף
                    st.subheader(f"📈 תוצאות החיזוי (מודל נבחר: {winner_model})")
                    if error_score > 0:
                        st.caption(f"שגיאת מודל (MAPE) בבדיקה לאחור: {error_score:.1%}")

                    # גרף משולב (היסטוריה + חיזוי)
                    fig = go.Figure()
                    
                    # היסטוריה
                    fig.add_trace(go.Scatter(
                        x=df_prophet['ds'], y=df_prophet['y'],
                        mode='lines+markers', name='מכירות בפועל',
                        line=dict(color='black', width=2)
                    ))
                    
                    # חיזוי
                    future_forecast = forecast[forecast['ds'] > df_prophet['ds'].max()]
                    fig.add_trace(go.Scatter(
                        x=future_forecast['ds'], y=future_forecast['yhat'],
                        mode='lines+markers', name='חיזוי',
                        line=dict(color='#3498db', width=2, dash='dash')
                    ))
                    
                    # רווח סמך (Confidence Interval) - רק אם קיים
                    if 'yhat_upper' in forecast.columns:
                        fig.add_trace(go.Scatter(
                            x=pd.concat([future_forecast['ds'], future_forecast['ds'][::-1]]),
                            y=pd.concat([future_forecast['yhat_upper'], future_forecast['yhat_lower'][::-1]]),
                            fill='toself', fillcolor='rgba(52, 152, 219, 0.2)',
                            line=dict(color='rgba(255,255,255,0)'),
                            name='טווח תחזית'
                        ))

                    fig.update_layout(
                        title=f"חיזוי מכירות: {selected_product_display} (מודל: {winner_model})",
                        xaxis_title="תאריך",
                        yaxis_title="כמות מכירות",
                        hovermode="x unified"
                    )
                    st.plotly_chart(fig, use_container_width=True)

                    # הצגת רכיבים (רק ל-Prophet)
                    if show_components:
                        if winner_model == 'Prophet':
                            st.subheader("🔍 רכיבי המודל")
                            fig_components = plot_components_plotly(model_obj, forecast)
                            st.plotly_chart(fig_components, use_container_width=True)
                        else:
                            st.info("פירוק לרכיבים זמין כרגע רק עבור מודל Prophet.")

                    # סיכום נומרי
                    st.subheader("📊 סיכום חיזוי")

                    if not future_forecast.empty:
                        col_sum1, col_sum2, col_sum3 = st.columns(3)

                        with col_sum1:
                            predicted_total = future_forecast['yhat'].sum()
                            st.metric("חיזוי סה\"כ (יחידות)", f"{predicted_total:,.0f}")

                        with col_sum2:
                            avg_predicted = future_forecast['yhat'].mean()
                            st.metric("ממוצע חודשי צפוי", f"{avg_predicted:,.1f}")

                        with col_sum3:
                            last_year_avg = df_prophet['y'].tail(12).mean() if len(df_prophet) >= 12 else df_prophet['y'].mean()
                            growth = ((avg_predicted - last_year_avg) / last_year_avg * 100) if last_year_avg > 0 else 0
                            st.metric("מגמת צמיחה", f"{growth:+.1f}%")
                            if len(df_prophet) > 0:
                                recent_avg = df_prophet['y'].tail(3).mean()
                                change_pct = ((avg_predicted - recent_avg) / recent_avg * 100) if recent_avg > 0 else 0
                                st.metric("שינוי צפוי", f"{change_pct:+.1f}%")

                        # טבלת חיזוי
                        with st.expander("📋 פירוט חיזוי חודשי"):
                            forecast_table = future_forecast[['ds', 'yhat', 'yhat_lower', 'yhat_upper']].copy()
                            forecast_table.columns = ['תאריך', 'חיזוי', 'גבול תחתון', 'גבול עליון']
                            forecast_table['תאריך'] = forecast_table['תאריך'].dt.strftime('%Y-%m')
                            st.dataframe(forecast_table.style.format({
                                'חיזוי': '{:,.0f}',
                                'גבול תחתון': '{:,.0f}',
                                'גבול עליון': '{:,.0f}'
                            }), use_container_width=True)

                except Exception as e:
                    st.error(f"שגיאה בחיזוי: {str(e)}")
                    import traceback
                    with st.expander("פרטי שגיאה"):
                        st.code(traceback.format_exc())


def forecast_all_products(df_full, df_trans):
    """חיזוי לכל המוצרים והמלצות מלאי על בסיס היסטוריה מלאה"""
    st.subheader("📊 חיזוי ביקוש לכל המוצרים")

    st.info("""
    💡 **מה המערכת תעשה:**
    1. תנתח את היסטוריית המכירות המלאה של כל מוצר (חודשית)
    2. תחזה את הביקוש העתידי באמצעות מודל Prophet
    3. תשווה למלאי הנוכחי ותמליץ על הזמנות רכש
    """)

    # הגדרות
    col1, col2, col3 = st.columns(3)

    with col1:
        forecast_months = st.slider("חודשים לחיזוי:", 1, 6, 3, key="all_forecast_months")

    with col2:
        min_sales = st.number_input("מכירות מינימום (יחידות):", 10, 1000, 50, step=10,
                                    help="רק מוצרים עם סה\"כ מכירות מעל ערך זה יחושבו")

    with col3:
        top_n = st.number_input("כמה מוצרים להציג:", 10, 100, 50, step=10)

    if st.button("🚀 בצע חיזוי לכל המוצרים", type="primary"):
        with st.spinner(f"מכין נתונים ומבצע חיזוי... (זה עשוי לקחת דקה או שתיים)"):

            # סינון מוצרים רלוונטיים (לפי טבלת המוצרים המסוכמת)
            df_active = df_full[df_full['total_sales'] >= min_sales].copy()

            if df_active.empty:
                st.error("לא נמצאו מוצרים עם מספיק מכירות")
                return

            # הכנת נתונים מרוכזת (אופטימיזציה)
            # במקום לסנן את הטרנזקציות בתוך הלולאה, נקבל את כל ההיסטוריה החודשית מראש
            df_trans['date_obj'] = pd.to_datetime(df_trans['date_obj'])
            
            # מסננים רק טרנזקציות של המוצרים הפעילים כדי לחסוך זיכרון
            active_ids = df_active['product_id'].unique()
            df_trans_active = df_trans[df_trans['product_id'].isin(active_ids)]
            
            # קיבוץ חודשי לכל המוצרים בבת אחת
            monthly_sales_all = df_trans_active.groupby(['product_id', pd.Grouper(key='date_obj', freq='M')])['quantity'].sum().reset_index()
            monthly_sales_all.rename(columns={'date_obj': 'ds', 'quantity': 'y'}, inplace=True)

            st.info(f"מחשב חיזויים ל-{len(df_active)} מוצרים פעילים...")

            # רשימת תוצאות
            results = []

            # Progress bar
            progress_bar = st.progress(0)
            status_text = st.empty()

            for idx, (_, product) in enumerate(df_active.iterrows()):
                try:
                    p_id = product['product_id']
                    
                    # עדכון progress
                    progress = (idx + 1) / len(df_active)
                    progress_bar.progress(progress)
                    status_text.text(f"מעבד {idx + 1}/{len(df_active)}: {product['product_name'][:30]}...")

                    # שליפת ההיסטוריה של המוצר הספציפי מהדאטה המוכנה
                    df_prophet = monthly_sales_all[monthly_sales_all['product_id'] == p_id].copy()
                    
                    # מיון לפי תאריך (חשוב ל-Prophet)
                    df_prophet = df_prophet.sort_values('ds')

                    if len(df_prophet) < 6: # מינימום נתונים
                        continue

                    # חיזוי
                    model = Prophet(
                        yearly_seasonality=True,
                        weekly_seasonality=False,
                        daily_seasonality=False,
                        seasonality_mode='multiplicative',
                        interval_width=0.8
                    )
                    
                    # השתקת לוגים של Prophet
                    with suppress_stdout_stderr():
                        model.fit(df_prophet)
                        future = model.make_future_dataframe(periods=forecast_months, freq='M')
                        forecast = model.predict(future)

                    # חישוב ביקוש עתידי
                    future_forecast = forecast[forecast['ds'] > df_prophet['ds'].max()]
                    predicted_demand = future_forecast['yhat'].sum()
                    avg_monthly_demand = future_forecast['yhat'].mean()

                    # השוואה למלאי נוכחי
                    current_stock = product.get('stock_balance', 0)
                    
                    # חישוב "כדאיות" וציון דחיפות
                    # כדאיות = ביקוש צפוי × (1 + קצב צמיחה)
                    recent_avg = df_prophet['y'].tail(3).mean()
                    growth_rate = ((avg_monthly_demand - recent_avg) / recent_avg) if recent_avg > 0 else 0
                    
                    # כמות מומלצת להחזקה (Buffer Stock)
                    # אם הצמיחה חיובית, נחזיק יותר מלאי ביטחון
                    buffer_factor = 1.2 if growth_rate > 0 else 1.1
                    recommended_stock = max(0, predicted_demand * buffer_factor)
                    
                    order_qty = max(0, recommended_stock - current_stock)
                    
                    # סטטוס
                    status = "תקין"
                    if current_stock == 0 and predicted_demand > 0:
                        status = "אזל מהמלאי (דחוף!)"
                    elif current_stock < predicted_demand:
                        status = "להזמין בקרוב"
                    elif current_stock > recommended_stock * 2:
                        status = "עודף מלאי"

                    if order_qty > 0: # שומרים רק אם יש המלצה להזמנה או שיש עניין מיוחד
                        results.append({
                            'product_id': p_id,
                            'product_name': product['product_name'],
                            'current_stock': current_stock,
                            'predicted_demand': predicted_demand,
                            'recommended_order': order_qty,
                            'growth_trend': growth_rate * 100,
                            'status': status
                        })

                except Exception as e:
                    continue

            progress_bar.empty()
            status_text.empty()

            if not results:
                st.warning("לא נמצאו המלצות רכש (המלאי מספק לכל המוצרים שנבדקו).")
                return

            # הצגת תוצאות
            df_results = pd.DataFrame(results)
            
            # מיון לפי דחיפות (כמות להזמנה * ביקוש)
            df_results = df_results.sort_values('recommended_order', ascending=False).head(top_n)

            st.subheader("📋 המלצות רכש חכמות (AI Forecasting)")
            
            st.dataframe(
                df_results.style.format({
                    'current_stock': '{:,.0f}',
                    'predicted_demand': '{:,.0f}',
                    'recommended_order': '{:,.0f}',
                    'growth_trend': '{:+.1f}%'
                }).background_gradient(subset=['recommended_order'], cmap='Reds'),
                use_container_width=True,
                column_config={
                    "product_name": "שם מוצר",
                    "current_stock": "מלאי נוכחי",
                    "predicted_demand": f"ביקוש צפוי ({forecast_months} חודשים)",
                    "recommended_order": "כמות להזמנה",
                    "growth_trend": "מגמת צמיחה",
                    "status": "סטטוס"
                },
                hide_index=True
            )
            
            # הורדה לאקסל
            csv = df_results.to_csv(index=False).encode('utf-8-sig')
            st.download_button(
                label="📥 הורד המלצות רכש",
                data=csv,
                file_name='smart_purchasing_recommendations.csv',
                mime='text/csv',
            )

# Context manager להשתקת הלוגים של Prophet
import os
import sys

class suppress_stdout_stderr(object):
    '''
    A context manager for doing a "deep suppression" of stdout and stderr in
    Python, i.e. will suppress all print, even from the C/C++ level.
    '''
    def __init__(self):
        self.null_fds = [os.open(os.devnull, os.O_RDWR) for x in range(2)]
        self.save_fds = [os.dup(1), os.dup(2)]

    def __enter__(self):
        os.dup2(self.null_fds[0], 1)
        os.dup2(self.null_fds[1], 2)

    def __exit__(self, *_):
        os.dup2(self.save_fds[0], 1)
        os.dup2(self.save_fds[1], 2)
        os.close(self.null_fds[0])
        os.close(self.null_fds[1])



def display_forecast_results(df_results, top_n, forecast_months):
    """הצגת תוצאות החיזוי"""

    st.markdown("---")
    st.header("📊 תוצאות וההמלצות")

    # סיכום כללי
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        total_predicted = df_results['predicted_demand'].sum()
        st.metric("סה\"כ ביקוש צפוי", f"{total_predicted:,.0f}")

    with col2:
        total_shortage = df_results['stock_shortage'].sum()
        st.metric("סה\"כ חוסר מלאי", f"{total_shortage:,.0f}")

    with col3:
        total_order_qty = df_results['order_qty'].sum()
        st.metric("כמות להזמנה", f"{total_order_qty:,.0f}")

    with col4:
        total_investment = df_results['investment_cost'].sum()
        st.metric("עלות השקעה", f"₪{total_investment:,.0f}")

    st.markdown("---")

    # --- טבלה מפורטת: Top N מוצרים ---
    st.subheader(f"🏆 Top {top_n} מוצרים מומלצים להחזקה במלאי")

    st.info(f"""
    💡 **מוצרים אלו נבחרו על בסיס:**
    - ביקוש עתידי צפוי ({forecast_months} חודשים)
    - קצב צמיחה
    - מצב מלאי נוכחי
    - כדאיות כלכלית
    """)

    # הכנת הטבלה
    df_top = df_results.head(top_n).copy()

    # עיצוב הטבלה
    display_columns = {
        'product_id': 'מזהה',
        'product_name': 'שם מוצר',
        'category': 'קטגוריה',
        'current_stock': 'מלאי נוכחי',
        'predicted_demand': f'ביקוש צפוי ({forecast_months} חודשים)',
        'avg_monthly_demand': 'ביקוש חודשי ממוצע',
        'recommended_stock': 'מלאי מומלץ',
        'order_qty': 'כמות להזמנה',
        'purchase_price': 'מחיר יחידה',
        'investment_cost': 'עלות השקעה',
        'growth_rate': 'צמיחה %',
        'worthiness_score': 'ציון כדאיות'
    }

    df_display = df_top[list(display_columns.keys())].copy()
    df_display.columns = list(display_columns.values())

    # עיצוב עם צבעים
    styled_df = df_display.style.format({
        'מלאי נוכחי': '{:,.0f}',
        f'ביקוש צפוי ({forecast_months} חודשים)': '{:,.0f}',
        'ביקוש חודשי ממוצע': '{:,.0f}',
        'מלאי מומלץ': '{:,.0f}',
        'כמות להזמנה': '{:,.0f}',
        'מחיר יחידה': '₪{:,.2f}',
        'עלות השקעה': '₪{:,.0f}',
        'צמיחה %': '{:+.1f}%',
        'ציון כדאיות': '{:,.0f}'
    }).background_gradient(
        subset=['ציון כדאיות'],
        cmap='RdYlGn',
        vmin=df_display['ציון כדאיות'].min(),
        vmax=df_display['ציון כדאיות'].max()
    ).background_gradient(
        subset=['צמיחה %'],
        cmap='RdYlGn',
        vmin=-50,
        vmax=50
    )

    st.dataframe(styled_df, use_container_width=True, height=600)

    st.markdown("---")

    # גרפים
    col_chart1, col_chart2 = st.columns(2)

    with col_chart1:
        st.subheader("📈 Top 10 לפי ביקוש צפוי")
        fig1 = px.bar(
            df_top.head(10),
            x='product_name',
            y='predicted_demand',
            color='growth_rate',
            color_continuous_scale='RdYlGn',
            labels={'predicted_demand': 'ביקוש צפוי', 'product_name': 'מוצר', 'growth_rate': 'צמיחה %'}
        )
        fig1.update_xaxes(tickangle=-45)
        st.plotly_chart(fig1, use_container_width=True)

    with col_chart2:
        st.subheader("💰 Top 10 לפי עלות השקעה")
        fig2 = px.bar(
            df_top.head(10),
            x='product_name',
            y='investment_cost',
            color='order_qty',
            labels={'investment_cost': 'עלות השקעה', 'product_name': 'מוצר', 'order_qty': 'כמות'}
        )
        fig2.update_xaxes(tickangle=-45)
        st.plotly_chart(fig2, use_container_width=True)

    st.markdown("---")

    # ייצוא
    st.subheader("📥 ייצוא תוצאות")

    col_exp1, col_exp2 = st.columns(2)

    with col_exp1:
        csv_top = df_display.to_csv(index=False).encode('utf-8-sig')
        st.download_button(
            f"📥 הורד Top {top_n}",
            data=csv_top,
            file_name=f"inventory_recommendations_top{top_n}_{datetime.now():%Y%m%d}.csv",
            mime="text/csv"
        )

    with col_exp2:
        csv_all = df_results.to_csv(index=False).encode('utf-8-sig')
        st.download_button(
            f"📥 הורד הכל ({len(df_results)} מוצרים)",
            data=csv_all,
            file_name=f"inventory_forecast_all_{datetime.now():%Y%m%d}.csv",
            mime="text/csv"
        )


from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler


def anomaly_detection_page():
    st.title("🚨 דוח חריגים ניהולי (Executive Report)")
    st.caption("ניתוח אוטומטי לאיתור סיכונים, טעויות תמחור ומלאי מת.")

    df_full = st.session_state.get('df_full')

    if df_full is None:
        st.warning("נא להעלות נתונים.")
        return

    # --- 1. מנוע ניתוח (מוסתר מהמשתמש) ---
    # אנחנו לא שואלים את המנהל מה לבחור. אנחנו בוחרים בשבילו את הפרמטרים הקריטיים.
    features = ['total_sales', 'stock_balance', 'purchase_price']

    # וידוא שהעמודות קיימות
    available_features = [f for f in features if f in df_full.columns]

    if len(available_features) < 2:
        st.error("חסרים נתונים קריטיים לניתוח (כמו מכירות, מלאי או מחיר).")
        return

    # כפתור הפעלה ראשי - ברור וגדול
    if st.button("🔎 סרוק את המערכת ואתר סיכונים", type="primary", use_container_width=True):

        with st.spinner("🤖 ה-AI סורק את המלאי, בודק תמחור ומזהה תבניות חריגות..."):

            # --- שלב א: מתמטיקה (Isolation Forest) ---
            # מכינים את הנתונים
            X = df_full[available_features].fillna(0)
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X)

            # מריצים מודל ברגישות בינונית (5% חריגים)
            model = IsolationForest(contamination=0.05, random_state=42)
            df_full['anomaly_score'] = model.fit_predict(X_scaled)

            # לוקחים רק את החריגים
            anomalies = df_full[df_full['anomaly_score'] == -1].copy()

            # --- שלב ב: תרגום לשפה עסקית (Business Logic Layer) ---
            # אנחנו מוסיפים "תווית עסקית" לכל חריגה כדי שהמנהל יבין מה הבעיה

            def tag_problem(row):
                # חוק 1: מלאי מת (הרבה מלאי, אפס מכירות)
                if row.get('stock_balance', 0) > 50 and row.get('total_sales', 0) < 5:
                    return "💀 מלאי מת (תקוע)"
                # חוק 2: טעות תמחור פוטנציאלית (מחיר 0 או נמוך מאוד)
                if row.get('purchase_price', 0) <= 0.1:
                    return "⚠️ מחיר חשוד (0 או נמוך)"
                # חוק 3: מכירות חריגות (מלאי נמוך, מכירות מטורפות)
                if row.get('stock_balance', 0) < 10 and row.get('total_sales', 0) > 100:
                    return "🔥 סכנת חוסר מלאי (מכירות גבוהות)"
                # חוק 4: ערך גבוה מאוד (סיכון כספי)
                if row.get('purchase_price', 0) * row.get('stock_balance', 0) > 50000:
                    return "💰 סיכון כספי גבוה (חריגת ערך)"

                return "❓ חריגה סטטיסטית (דורש בדיקה)"

            anomalies['problem_type'] = anomalies.apply(tag_problem, axis=1)

            # מיון: הכי דחופים למעלה (לפי ערך כספי)
            if 'inventory_value' in anomalies.columns:
                anomalies = anomalies.sort_values('inventory_value', ascending=False)

        # --- שלב ג: תצוגה ניהולית (Dashboard) ---

        # 1. תקציר מנהלים (KPIs)
        st.markdown("---")
        st.subheader("📊 תמונת מצב")

        kpi1, kpi2, kpi3 = st.columns(3)

        total_risk_value = 0
        if 'inventory_value' in anomalies.columns:
            total_risk_value = anomalies['inventory_value'].sum()

        kpi1.metric("ערך מלאי בסיכון", f"₪{total_risk_value:,.0f}", help="שווי כולל של הפריטים החריגים")
        kpi2.metric("פריטים דורשי טיפול", f"{len(anomalies)}", "מתוך הקטלוג")

        most_common_issue = anomalies['problem_type'].mode()[0] if not anomalies.empty else "אין"
        kpi3.metric("הבעיה הנפוצה ביותר", most_common_issue)

        st.markdown("---")

        # 2. הניתוח של הסוכן (ה"מוח")
        st.subheader("🧠 ניתוח והמלצות (AI Analyst)")

        with st.chat_message("assistant"):
            with st.spinner("הסוכן מנסח המלצות למנהלים..."):
                # לוקחים את 5 הבעיות הכי "יקרות"
                top_issues = anomalies.head(5)[['product_name', 'problem_type', 'stock_balance', 'total_sales']]

                prompt = f"""
                אתה יועץ עסקי למנכ"ל החברה.
                ביצענו סריקה ומצאנו {len(anomalies)} מוצרים חריגים בשווי כולל של {total_risk_value} ש"ח.

                הנה 5 הבעיות הגדולות ביותר (לפי שווי כספי):
                {top_issues.to_string(index=False)}

                כתוב סיכום מנהלים קצר (בעברית).
                אל תדבר על אלגוריתמים. דבר על כסף ופעולות.

                מבנה התשובה:
                1. **שורה תחתונה:** משפט מחץ על מצב הסיכון.
                2. **מוקדים לטיפול:** התייחסות קצרה למוצרים בטבלה (למשל: "יש לשים לב למוצר X שתקוע במלאי").
                3. **פעולות מומלצות:** 3 בולטים של פעולות פרקטיות (למשל: "לבצע ספירת מלאי", "לצאת למבצע חיסול").
                """

                agent = get_agent_for_data(df_full)
                if agent:
                    try:
                        response = agent.invoke(prompt)
                        ai_text = response['output'] if isinstance(response, dict) else str(response)
                        st.write(ai_text)
                    except:
                        st.error("הסוכן לא זמין כרגע, אך הנתונים בטבלה למטה מדויקים.")
                else:
                    st.info("ניתוח AI אינו זמין. אנא הסתמך על הטבלה למטה.")

                # 3. טבלת "משימות לביצוע" (Action Items)
                st.subheader("📋 רשימת פריטים לטיפול מיידי")

                # מילון המרה לשמות עבריים
                display_cols = {
                    'product_name': 'שם המוצר',
                    'problem_type': '🔴 סוג הבעיה (AI)',
                    'stock_balance': 'מלאי',
                    'total_sales': 'מכירות',
                    'purchase_price': 'מחיר עלות'
                }

                # סינון עמודות שקיימות בנתונים
                final_cols = [c for c in display_cols.keys() if c in anomalies.columns]

                # יצירת הדאטה-פריים הסופי עם השמות החדשים
                df_styled = anomalies[final_cols].rename(columns=display_cols)

                # מציאת השם החדש של העמודה (בעברית) כדי להחיל עליה את הצבע
                col_to_color = display_cols['problem_type']

                # הצגת הטבלה עם העיצוב המתוקן
                # שימו לב: ב-subset אנחנו משתמשים בשם העמודה החדש (בעברית)
                if col_to_color in df_styled.columns:
                    st.dataframe(
                        df_styled.style.applymap(
                            lambda v: 'color: #FF4B4B; font-weight: bold;' if isinstance(v, str) and (
                                        '💀' in v or '🔥' in v) else '',
                            subset=[col_to_color]
                        ),
                        use_container_width=True,
                        height=400
                    )
                else:
                    st.dataframe(df_styled, use_container_width=True, height=400)

                # הורדה למנהלים
                st.download_button(
                    "📥 הורד דוח מנהלים (Excel)",
                    data=df_styled.to_csv(index=False).encode('utf-8-sig'),
                    file_name="executive_risk_report.csv",
                    mime="text/csv"
                )

@st.cache_data
def load_and_validate_sim_file(uploaded_file):
    """
    טוען קובץ סימולציה, מטפל בקידוד ובודק עמודות חובה.
    מחזיר DataFrame אם הצליח, אחרת מחזיר None.
    """
    df_sim = None
    encodings_to_try = ['utf-8', 'latin1', 'windows-1255', 'iso-8859-8']
    uploaded_file.seek(0)

    for encoding in encodings_to_try:
        try:
            df_sim = pd.read_csv(uploaded_file, encoding=encoding)
            st.success(f"קובץ '{uploaded_file.name}' נטען (בקידוד: {encoding})")
            break
        except UnicodeDecodeError:
            uploaded_file.seek(0)
            continue
        except Exception as e:
            st.error(f"שגיאה בקריאת הקובץ '{uploaded_file.name}': {e}")
            return None

    if df_sim is None:
        st.error(f"שגיאת קידוד בקובץ '{uploaded_file.name}'. לא הצלחנו לפענח אותו.")
        return None

    REQUIRED_COLS = ['Station_Name', 'Wait_Time', 'Process_Time', 'Defective', 'Arrival_Time']
    missing_cols = [col for col in REQUIRED_COLS if col not in df_sim.columns]

    if missing_cols:
        st.error(f"בקובץ '{uploaded_file.name}' חסרות עמודות: {', '.join(missing_cols)}")
        return None

    return df_sim


def process_sim_data(_df_sim):
    """
    מקבל DataFrame גולמי ומבצע את כל החישובים והקיבוצים.
    מחזיר DataFrame מקובץ (df_agg) ונתוני KPIs.
    """
    df_sim = _df_sim.copy()
    try:
        df_sim['Wait_Time'] = pd.to_numeric(df_sim['Wait_Time'])
        df_sim['Process_Time'] = pd.to_numeric(df_sim['Process_Time'])
        df_sim['Defective'] = pd.to_numeric(df_sim['Defective'])

        df_agg = df_sim.groupby('Station_Name').agg(
            avg_wait=('Wait_Time', 'mean'),
            avg_process=('Process_Time', 'mean'),
            total_defects=('Defective', 'sum')
        ).reset_index()

        bottleneck_station = df_agg.loc[df_agg['avg_wait'].idxmax()]
        total_wait_time = df_sim['Wait_Time'].sum()
        slowest_station = df_agg.loc[df_agg['avg_process'].idxmax()]
        total_defects_all = df_sim['Defective'].sum()

        process_flow = [
            'Order_Intake', 'Parts_Procurement', 'Warehouse_Logistics',
            'QA_Check', 'Shipping'
        ]

        df_agg_sorted = df_agg.set_index('Station_Name').reindex(process_flow).reset_index()

        kpi_data = {
            'bottleneck_station': bottleneck_station,
            'total_wait_time': total_wait_time,
            'slowest_station': slowest_station,
            'total_defects_all': total_defects_all,
            'max_wait': df_agg_sorted['avg_wait'].max(),
            'bottleneck_name': bottleneck_station['Station_Name']
        }

        st.session_state.sim_df = df_sim
        st.session_state.sim_agg = df_agg_sorted
        st.session_state.sim_kpi = kpi_data

        return df_agg_sorted, kpi_data, df_sim

    except Exception as e:
        st.error(f"אירעה שגיאה בעיבוד הנתונים: {e}")
        st.session_state.sim_df = None
        st.session_state.sim_agg = None
        st.session_state.sim_kpi = None
        return None, None, None


def draw_process_heatmap(df_agg_sorted, kpi_data, time_unit, title="מפת תהליך ויזואלית (Heatmap)",
                         global_max_wait=None):
    st.header(title)
    bottleneck_name = kpi_data['bottleneck_name']
    max_wait = global_max_wait if global_max_wait is not None else kpi_data['max_wait']

    def get_color_from_wait(wait_time, max_wait):
        if max_wait == 0 or pd.isna(wait_time): return '#E0E0E0'
        ratio = wait_time / max_wait
        if ratio > 0.66: return '#FFB3B3'
        if ratio > 0.33: return '#FFFFA3'
        return '#B3FFB3'

    card_style = """
    <style>
    .card {
        border: 1px solid #ddd; border-radius: 10px; padding: 15px; text-align: center;
        height: 220px; background-color: var(--bg-color, #F0F0E0);
        display: flex; flex-direction: column; justify-content: center;
        box-shadow: 0 4px 8px 0 rgba(0,0,0,0.1); color: #111111 !important;
        transition: all 0.3s ease;
    }
    .card h4 { font-size: 1.1em; margin-bottom: 10px; font-weight: bold; color: #111111 !important; }
    .card p { font-size: 0.95em; margin: 5px 0; color: #111111 !important; }
    .arrow { display: flex; align-items: center; justify-content: center; height: 220px; font-size: 2.5em; color: #888; }
    @keyframes pulse-animation {
      0% { transform: scale(1); box-shadow: 0 4px 8px 0 rgba(0,0,0,0.1); }
      50% { transform: scale(1.03); box-shadow: 0 8px 16px 0 rgba(255,100,100,0.4); }
      100% { transform: scale(1); box-shadow: 0 4px 8px 0 rgba(0,0,0,0.1); }
    }
    .bottleneck-pulse { animation: pulse-animation 2s infinite ease-in-out; border: 2px solid #FF6347 !important; }
    </style>
    """
    st.markdown(card_style, unsafe_allow_html=True)

    col_specs = [3, 1, 3, 1, 3, 1, 3, 1, 3]
    cols = st.columns(col_specs)
    station_data = df_agg_sorted.set_index('Station_Name').to_dict('index')

    col_index = 0
    for i, station_name in enumerate(df_agg_sorted['Station_Name']):
        data = station_data.get(station_name)
        animation_class = "bottleneck-pulse" if station_name == bottleneck_name else ""

        if data and not pd.isna(data['avg_wait']):
            color = get_color_from_wait(data['avg_wait'], max_wait)
            html_content = f"""
            <div class="card {animation_class}" style="--bg-color: {color};">
                <h4>{station_name}</h4>
                <p>⏰ <b>זמן המתנה:</b> {data['avg_wait']:.2f} {time_unit}</p>
                <p>⚙️ <b>זמן טיפול:</b> {data['avg_process']:.2f} {time_unit}</p>
                <p>❌ <b>פגומים:</b> {int(data['total_defects'])}</p>
            </div>
            """
        else:
            html_content = f"""
            <div class="card {animation_class}"> <h4>{station_name}</h4> <p>אין נתונים</p> </div>
            """

        cols[col_index].markdown(html_content, unsafe_allow_html=True)
        col_index += 1

        if i < len(df_agg_sorted) - 1:
            cols[col_index].markdown("<div class='arrow'>→</div>", unsafe_allow_html=True)
            col_index += 1

    st.info(
        "המפה מציגה את זרימת התהליך. תחנות צבועות ב**אדום** הן צווארי הבקבוק הראשיים (זמן המתנה גבוה). תחנות ב**צהוב** הן בעדיפות משנית. תחנות ב**ירוק** תקינות.")


def draw_single_analysis(df_agg_sorted, kpi_data, df_sim, time_unit):
    st.header("מדדי ביצוע מרכזיים (KPIs)")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("צוואר הבקבוק הראשי (Bottleneck)",
                kpi_data['bottleneck_station']['Station_Name'],
                f"{kpi_data['bottleneck_station']['avg_wait']:.2f} {time_unit} (מתנה ממוצע)")
    col2.metric("סך זמן המתנה (בזבוז)", f"{kpi_data['total_wait_time']:.2f} {time_unit}")
    col3.metric("התחנה האיטית ביותר (יעילות)",
                kpi_data['slowest_station']['Station_Name'],
                f"{kpi_data['slowest_station']['avg_process']:.2f} {time_unit} (טיפול ממוצע)")
    col4.metric("סך פגומים", f"{int(kpi_data['total_defects_all'])} יח'")

    st.markdown("---")
    draw_process_heatmap(df_agg_sorted, kpi_data, time_unit, title="מפת תהליך ויזואלית (Heatmap)")
    st.markdown("---")

    st.header("ניתוח זמן כולל בתחנה (תור מול טיפול)")
    df_melted = df_agg_sorted.melt(id_vars='Station_Name',
                                   value_vars=['avg_wait', 'avg_process'],
                                   var_name='סוג זמן', value_name='זמן ממוצע')
    df_melted['סוג זמן'] = df_melted['סוג זמן'].map({
        'avg_wait': 'זמן המתנה (תור)', 'avg_process': 'זמן טיפול (יעילות)'
    })
    fig_stacked = px.bar(df_melted, x='Station_Name', y='זמן ממוצע', color='סוג זמן',
                         title="זמן ממוצע בתחנה: תור מול טיפול", barmode='stack',
                         color_discrete_map={'זמן המתנה (תור)': '#FF6347', 'זמן טיפול (יעילות)': '#4682B4'})
    st.plotly_chart(fig_stacked, use_container_width=True, key="sim_stacked_chart")
    st.markdown("---")

    st.header("טבלת נתונים מסכמת (לפי תחנה)")
    df_display = df_agg_sorted.copy()
    df_display.columns = ['שם תחנה', 'זמן המתנה ממוצע', 'זמן טיפול ממוצע', 'סך פגומים']
    st.dataframe(df_display.set_index('שם תחנה'), use_container_width=True, key="sim_summary_table")
    st.markdown("---")

    with st.expander("הצג נתונים גולמיים (Raw Data)"):
        st.dataframe(df_sim, key="sim_raw_data_table")


def draw_comparison_analysis(baseline_agg, baseline_kpi, scenario_agg, scenario_kpi, time_unit, global_max_wait):
    st.header("השוואת מדדי ביצוע מרכזיים (KPIs)")

    bn_name = baseline_kpi['bottleneck_name']
    bn_baseline_val = baseline_kpi['bottleneck_station']['avg_wait']
    bn_scenario_val = scenario_agg.loc[scenario_agg['Station_Name'] == bn_name, 'avg_wait'].iloc[0]
    bn_delta_val = bn_scenario_val - bn_baseline_val
    bn_delta_pct = (bn_delta_val / bn_baseline_val) * 100

    tw_baseline_val = baseline_kpi['total_wait_time']
    tw_scenario_val = scenario_kpi['total_wait_time']
    tw_delta_val = tw_scenario_val - tw_baseline_val
    tw_delta_pct = (tw_delta_val / tw_baseline_val) * 100

    d_baseline_val = baseline_kpi['total_defects_all']
    d_scenario_val = scenario_kpi['total_defects_all']
    d_delta_val = d_scenario_val - d_baseline_val
    d_delta_pct = 0.0
    if d_baseline_val > 0:
        d_delta_pct = (d_delta_val / d_baseline_val) * 100

    col1, col2, col3 = st.columns(3)

    col1.metric(
        label=f"זמן המתנה בצוואר הבקבוק ({bn_name}) (מ-{bn_baseline_val:.2f} ל-{bn_scenario_val:.2f})",
        value=f"{bn_delta_val:+.2f} {time_unit}",
        delta=f"{bn_delta_pct:.1f}%",
        delta_color="inverse"
    )
    col2.metric(
        label=f"סך זמן המתנה (מ-{tw_baseline_val:.2f} ל-{tw_scenario_val:.2f})",
        value=f"{tw_delta_val:+.2f} {time_unit}",
        delta=f"{tw_delta_pct:.1f}%",
        delta_color="inverse"
    )
    col3.metric(
        label=f"סך פגומים (מ-{d_baseline_val:.0f} ל-{d_scenario_val:.0f})",
        value=f"{d_delta_val:+.0f} יח'",
        delta=f"{d_delta_pct:.1f}%" if d_baseline_val > 0 else None,
        delta_color="inverse"
    )

    st.markdown("---")
    draw_process_heatmap(baseline_agg, baseline_kpi, time_unit, title="מפת תהליך: בסיס (Baseline)",
                         global_max_wait=global_max_wait)
    st.markdown("---")
    draw_process_heatmap(scenario_agg, scenario_kpi, time_unit, title="מפת תהליך: תרחיש (Scenario)",
                         global_max_wait=global_max_wait)
    st.markdown("---")

    st.header("השוואת זמן המתנה ממוצע (תור)")
    df_compare = pd.merge(baseline_agg[['Station_Name', 'avg_wait']],
                          scenario_agg[['Station_Name', 'avg_wait']],
                          on='Station_Name', suffixes=('_בסיס', '_תרחיש'))
    df_compare_melted = df_compare.melt(id_vars='Station_Name', var_name='תרחיש', value_name='זמן המתנה ממוצע')
    fig_grouped = px.bar(df_compare_melted, x='Station_Name', y='זמן המתנה ממוצע',
                         color='תרחיש', barmode='group',
                         title=f"השוואת זמן המתנה (ב-{time_unit}) לפי תחנה")
    st.plotly_chart(fig_grouped, use_container_width=True, key="sim_grouped_chart")
    st.markdown("---")

    st.header("טבלת השוואה מפורטת")
    df_table_compare = df_compare.copy()
    df_table_compare['הפרש (זמן)'] = df_table_compare['avg_wait_תרחיש'] - df_table_compare['avg_wait_בסיס']
    df_table_compare['הפרש (%)'] = (df_table_compare['הפרש (זמן)'] / df_table_compare['avg_wait_בסיס']) * 100
    df_styled = df_table_compare.set_index('Station_Name').style.format({
        'avg_wait_בסיס': '{:,.2f}', 'avg_wait_תרחיש': '{:,.2f}',
        'הפרש (זמן)': '{:,.2f}', 'הפרש (%)': '{:,.1f}%'
    })
    df_styled = df_styled.background_gradient(cmap='RdYlGn_r', subset=['הפרש (%)'])
    st.dataframe(df_styled, use_container_width=True, key="sim_compare_table")


# --- ⬇️ ⬇️ ⬇️ התחלה: פונקציות חדשות ללשונית "מה-אם" ⬇️ ⬇️ ⬇️ ---

@st.cache_data
def analyze_all_stations(df):
    """
    מבצע ניתוח סטטיסטי על כל התחנות ב-DataFrame.
    """
    station_options = df['Station_Name'].unique()
    all_station_params = {}

    for station_name in station_options:
        station_df = df[df['Station_Name'] == station_name].copy()
        if station_df.empty:
            continue

        process_times = station_df['Process_Time'].dropna()
        if process_times.empty or process_times.mean() == 0:
            continue

        pt_mean = process_times.mean()
        pt_var = process_times.var()
        pt_cs2 = pt_var / (pt_mean ** 2)
        mu_rate = 1 / pt_mean

        station_df = station_df.sort_values(by='Arrival_Time')
        inter_arrival_times = station_df['Arrival_Time'].diff().dropna()
        if inter_arrival_times.empty or inter_arrival_times.mean() == 0:
            continue

        iat_mean = inter_arrival_times.mean()
        iat_var = inter_arrival_times.var()
        iat_ca2 = iat_var / (iat_mean ** 2)
        lambda_rate = 1 / iat_mean

        all_station_params[station_name] = {
            "lambda": lambda_rate, "mu": mu_rate,
            "Ca2": iat_ca2, "Cs2": pt_cs2
        }
    return all_station_params


def run_queueing_model(lambda_rate, mu_rate, c, Ca2, Cs2):
    """
    מריץ מודל תורים M/G/c באמצעות קירוב Allen-Cunneen.
    """
    if c <= 0 or mu_rate <= 0 or lambda_rate <= 0:
        return {"Wq": 0, "Lq": 0, "rho": 0, "total_wait": 0}

    rho = lambda_rate / (c * mu_rate)
    if rho >= 1.0:
        return {"Wq": float('inf'), "Lq": float('inf'), "rho": rho, "total_wait": float('inf')}

    cr = c * rho
    erlang_b = cr / (1 + cr)
    for i in range(2, c + 1):
        erlang_b = (cr * erlang_b) / (i + cr * erlang_b)

    erlang_c = erlang_b / (1 - rho + rho * erlang_b)
    wq_mmc = (erlang_c / (c * mu_rate * (1 - rho)))

    wq_mgc = wq_mmc * ((Ca2 + Cs2) / 2)
    lq_mgc = lambda_rate * wq_mgc

    return {"Wq": wq_mgc, "Lq": lq_mgc, "rho": rho}  # ⭐️ עדכון: החזרת Lq הרגיל


def style_delta_table(val, inverse=False):
    """
    צובע את רקע התא בירוק או אדום בהתאם לערך האחוזים.
    אם inverse=True, ירוק הוא שלילי (טוב יותר).
    """
    color = ''
    val_num = float(val) if isinstance(val, (int, float)) else 0.0

    # ⭐️ עדכון: inverse=True אומר ששיפור הוא שלילי (ירוק)
    if inverse:
        if val_num < -5.0:  # שיפור משמעותי
            color = '#B3FFB3'
        elif val_num > 5.0:  # הרעה משמעותית
            color = '#FFB3B3'
    else:  # רגיל (גבוה זה טוב)
        if val_num > 5.0:
            color = '#B3FFB3'
        elif val_num < -5.0:
            color = '#FFB3B3'

    if color:
        return f'background-color: {color}; color: black;'
    else:  # שינוי זניח
        return 'color: white;'  # 'white' עבור Dark Mode


def get_results_for_config(worker_array, station_names, station_params, current_config):
    """
    פונקציית עזר לחישוב תוצאות עבור תצורה נתונה.
    """
    total_cost = 0
    total_Lq = 0
    total_lambda = 0
    results = {}
    for i, station in enumerate(station_names):
        c = int(worker_array[i])
        cost = current_config[station]['cost']
        total_cost += c * cost

        params = station_params[station]
        res = run_queueing_model(params['lambda'], params['mu'], c, params['Ca2'], params['Cs2'])
        results[station] = {'c': c, 'Wq': res['Wq'], 'Lq': res['Lq'], 'rho': res['rho']}
        total_Lq += res['Lq']
        total_lambda += params['lambda']

    total_Wq_avg = total_Lq / total_lambda if total_lambda > 0 else 0
    return results, total_cost, total_Lq, total_Wq_avg


# --- ⬇️ ⬇️ ⬇️ הפונקציה הראשית של העמוד ⬇️ ⬇️ ⬇️ ---

def simulation_analysis_page():
    st.title("🔬 ניתוח סימולציית תהליך (Anylogic)")

    if 'sim_time_unit' not in st.session_state:
        st.session_state.sim_time_unit = "שעות"

    time_unit = st.text_input(
        "הגדר יחידת זמן (למשל: ימים, שעות):",
        value=st.session_state.sim_time_unit
    )
    st.session_state.sim_time_unit = time_unit

    st.markdown("---")

    tab1, tab2, tab3 = st.tabs(["ניתוח שרשרת", "השוואת תרחישים", "מחשבון אופטימיזציה (What-if)"])

    with tab1:
        st.header("ניתוח קובץ בודד")
        uploaded_file = st.file_uploader("בחר קובץ CSV או TXT", type=["csv", "txt"], key="sim_uploader_single")

        if uploaded_file:
            df_sim = load_and_validate_sim_file(uploaded_file)
            if df_sim is not None:
                df_agg_sorted, kpi_data, df_sim_processed = process_sim_data(df_sim)
                if df_agg_sorted is not None:
                    draw_single_analysis(df_agg_sorted, kpi_data, df_sim_processed, time_unit)

    with tab2:
        st.header("השוואת שני תרחישים (What-If)")
        col1, col2 = st.columns(2)
        with col1:
            file_baseline = st.file_uploader("1. העלה קובץ בסיס (Baseline)", type=["csv", "txt"],
                                             key="sim_uploader_base")
        with col2:
            file_scenario = st.file_uploader("2. העלה קובץ תרחיש (Scenario)", type=["csv", "txt"],
                                             key="sim_uploader_scenario")

        if file_baseline and file_scenario:
            df_base = load_and_validate_sim_file(file_baseline)
            df_scenario = load_and_validate_sim_file(file_scenario)

            if df_base is not None and df_scenario is not None:
                baseline_agg, baseline_kpi, _ = process_sim_data(df_base)
                scenario_agg, scenario_kpi, _ = process_sim_data(df_scenario)

                if baseline_agg is not None and scenario_agg is not None:
                    st.markdown("---")
                    st.subheader("תוצאות ההשוואה")

                    global_max_wait = max(baseline_kpi['max_wait'], scenario_kpi['max_wait'])
                    draw_comparison_analysis(baseline_agg, baseline_kpi, scenario_agg, scenario_kpi, time_unit,
                                             global_max_wait)

    with tab3:
        # --- ⭐️⭐️⭐️ לשונית What-if חדשה ⭐️⭐️⭐️ ---
        st.header("מחשבון אופטימיזציה")

        if 'sim_df' not in st.session_state or st.session_state.sim_df is None:
            st.warning("אנא העלה קובץ נתונים בלשונית 'ניתוח שרשרת' תחילה כדי להפעיל את המחשבון.", icon="👈")
        else:
            df = st.session_state.sim_df

            if st.button("🔬 בצע ניתוח AI לכל המערכת", key="what_if_analyze_all_btn"):
                with st.spinner("מנתח התפלגויות וקצבי הגעה עבור כל התחנות..."):
                    all_station_params = analyze_all_stations(df)
                    st.session_state.all_station_params = all_station_params
                    st.success("ניתוח המערכת הושלם. כעת ניתן להגדיר אילוצים.")

            if 'all_station_params' in st.session_state and st.session_state.all_station_params:
                st.info("ניתוח ה-AI זיהה את הפרמטרים התפעוליים. כעת, הזן את הנתונים העסקיים.")

                station_params = st.session_state.all_station_params
                station_names = list(station_params.keys())

                with st.form(key="optimization_form"):
                    st.subheader("1. הגדר מצב בסיס (עלויות ועובדים)")
                    current_config = {}
                    for station in station_names:
                        st.markdown(f"**{station}**")
                        cols = st.columns(2)
                        current_config[station] = {
                            'workers': cols[0].number_input(f"מספר עובדים נוכחי ({station})", min_value=1, value=1,
                                                            key=f"workers_{station}"),
                            'cost': cols[1].number_input(f"עלות עובד זה (ל-{time_unit})", min_value=0, value=50,
                                                         key=f"cost_{station}")
                        }

                    st.markdown("---")
                    st.subheader("2. הגדר יעד אופטימיזציה")

                    # --- ⭐️⭐️⭐️ בחירת מטרה ⭐️⭐️⭐️ ---
                    goal = st.selectbox("מה המטרה?",
                                        ["למזער את סך זמן ההמתנה (תחת אילוץ תקציב)",
                                         "למזער עלות (תחת אילוץ זמן המתנה)"],
                                        key="opt_goal")

                    constraint_value = 0
                    if goal == "למזער את סך זמן ההמתנה (תחת אילוץ תקציב)":
                        constraint_value = st.number_input(f"מה התקציב הכולל *החדש* שלך (ל-{time_unit})?", min_value=0,
                                                           value=1000, key="max_budget")
                    else:  # למזער עלות
                        constraint_value = st.number_input(f"מהו יעד זמן ההמתנה הממוצע (ל-{time_unit})?", min_value=0.0,
                                                           value=10.0, format="%.2f", key="max_wait")
                    # --- ⭐️⭐️⭐️ סוף בחירת מטרה ⭐️⭐️⭐️ ---

                    submitted = st.form_submit_button("🚀 מצא פתרון אופטימלי")

                if submitted:
                    with st.spinner("מריץ אופטימיזציה... (בודק אלפי תרחישים)"):

                        # --- ⭐️⭐️⭐️ לוגיקת אופטימיזציה גמישה ⭐️⭐️⭐️ ---

                        # 1. חישוב סך ה-lambda של המערכת
                        total_lambda_system = sum(params['lambda'] for params in station_params.values())
                        if total_lambda_system == 0:
                            st.error("שגיאה: לא ניתן לחשב את סך קצב ההגעה למערכת.")
                            return

                        # 2. הגדר פונקציית מטרה גמישה
                        def objective_func(worker_array, *args):
                            # פרסר ארגומנטים
                            station_names, station_params, current_config, goal, constraint_value = args

                            total_cost = 0
                            total_Lq = 0

                            for i, station in enumerate(station_names):
                                c = int(worker_array[i])
                                cost = current_config[station]['cost']
                                total_cost += c * cost

                                params = station_params[station]
                                res = run_queueing_model(params['lambda'], params['mu'], c, params['Ca2'],
                                                         params['Cs2'])
                                total_Lq += res['Lq']

                            total_Wq_avg = total_Lq / total_lambda_system

                            if goal == "למזער את סך זמן ההמתנה (תחת אילוץ תקציב)":
                                if total_cost > constraint_value:
                                    return 1e9 + (total_cost - constraint_value)  # עונש כבד על חריגה + גודל החריגה
                                else:
                                    return total_Lq  # המטרה: למזער את סך ההזמנות בתור
                            else:  # "למזער עלות (תחת אילוץ זמן המתנה)"
                                if total_Wq_avg > constraint_value:
                                    return 1e9 + (total_Wq_avg - constraint_value)  # עונש כבד על חריגה
                                else:
                                    return total_cost  # המטרה: למזער עלות

                        # 3. הגדר טווחי חיפוש (±2 מכל צד, מינימום 1)
                        ranges = []
                        for station in station_names:
                            c_current = current_config[station]['workers']
                            c_min = max(1, c_current - 2)
                            c_max = c_current + 3  # +3 כי stop לא כולל
                            ranges.append(slice(c_min, c_max, 1))

                        # 4. הרץ אופטימיזציית Brute-force
                        args_for_func = (station_names, station_params, current_config, goal, constraint_value)
                        optimal_workers_array = brute(objective_func, ranges, args=args_for_func, finish=None, Ns=None)

                        # 5. חשב תוצאות
                        current_workers_array = [current_config[s]['workers'] for s in station_names]
                        res_before, cost_before, lq_before, wq_before = get_results_for_config(current_workers_array,
                                                                                               station_names,
                                                                                               station_params,
                                                                                               current_config)
                        res_after, cost_after, lq_after, wq_after = get_results_for_config(optimal_workers_array,
                                                                                           station_names,
                                                                                           station_params,
                                                                                           current_config)

                        # --- 6. הצג תוצאות ---
                        st.subheader("🎉 הפתרון האופטימלי")

                        df_data = {
                            "תחנה": station_names,
                            "עובדים (קיים)": [res_before[s]['c'] for s in station_names],
                            "עובדים (מומלץ)": [res_after[s]['c'] for s in station_names],
                            "זמן המתנה (קיים)": [res_before[s]['Wq'] for s in station_names],
                            "זמן המתנה (מומלץ)": [res_after[s]['Wq'] for s in station_names]
                        }
                        df_results = pd.DataFrame(df_data).set_index("תחנה")
                        df_results['שינוי (עובדים)'] = df_results['עובדים (מומלץ)'] - df_results['עובדים (קיים)']

                        st.dataframe(df_results.style.format({
                            "זמן המתנה (קיים)": "{:,.2f}",
                            "זמן המתנה (מומלץ)": "{:,.2f}"
                        }).applymap(
                            lambda x: 'background-color: #FFB3B3; color: black;' if x < 0 else (
                                'background-color: #B3FFB3; color: black;' if x > 0 else ''),
                            subset=['שינוי (עובדים)']
                        ), use_container_width=True)

                        st.markdown("---")
                        st.subheader("סיכום כלכלי ותפעולי")

                        df_summary_data = {
                            "מדד": [
                                f"💰 עלות כוללת (ל-{time_unit})",
                                f"⏰ סך זמן המתנה ממוצע ({time_unit})",
                                "👥 סך הזמנות ממתינות (ממוצע)"
                            ],
                            "מצב קיים": [cost_before, wq_before, lq_before],
                            "תרחיש אופטימלי": [cost_after, wq_after, lq_after],
                        }
                        df_summary = pd.DataFrame(df_summary_data).set_index("מדד")

                        # ודא חלוקה בטוחה
                        if cost_before > 0:
                            cost_pct = ((cost_after - cost_before) / cost_before) * 100
                        else:
                            cost_pct = float('inf') if cost_after > 0 else 0.0

                        if wq_before > 0:
                            wq_pct = ((wq_after - wq_before) / wq_before) * 100
                        else:
                            wq_pct = float('inf') if wq_after > 0 else 0.0

                        if lq_before > 0:
                            lq_pct = ((lq_after - lq_before) / lq_before) * 100
                        else:
                            lq_pct = float('inf') if lq_after > 0 else 0.0

                        df_summary['שינוי (%)'] = [cost_pct, wq_pct, lq_pct]

                        # החלת עיצוב מותנה
                        styled_summary = df_summary.style.format({
                            "מצב קיים": "₪{:,.2f}",
                            "תרחיש אופטימלי": "₪{:,.2f}",
                            "שינוי (%)": "{:,.1f}%"
                        })

                        # ⭐️ עדכון: החלת העיצוב החדש לפי סוג המדד ⭐️
                        styled_summary = styled_summary.apply(
                            lambda s: [style_delta_table(val, inverse=True) for val in s], subset=['שינוי (%)'])
                        styled_summary = styled_summary.apply(lambda s: [style_delta_table(val,
                                                                                           inverse=False) if s.name == f"💰 עלות כוללת (ל-{time_unit})" else style_delta_table(
                            val, inverse=True) for val in s], subset=['שינוי (%)'])

                        st.dataframe(styled_summary, use_container_width=True)


# הוסף את זה ל-page_functions.py

def customers_agents_page():
    st.title("👥 ניתוח לקוחות וסוכנים")

    # שליפת הדאטה הגולמי (הטרנזקציוני)
    df_trans = st.session_state.get('df_transactions')

    if df_trans is None:
        st.warning("לא נמצאו נתונים טרנזקציוניים. אנא טען מחדש את הקובץ.")
        return

    # --- פילטרים ---
    with st.expander("🎯 סינון נתונים", expanded=False):
        col1, col2 = st.columns(2)
        with col1:
            years = sorted(df_trans['year'].unique(), reverse=True)
            selected_years = st.multiselect("בחר שנים:", years, default=years)
        
        # סינון הדאטה
        if selected_years:
            df_filtered = df_trans[df_trans['year'].isin(selected_years)]
        else:
            df_filtered = df_trans

    # טאבים לניווט פנימי
    tab1, tab2 = st.tabs(["📊 סקירה כללית", "🧠 ניתוח עומק (RFM)"])

    # === טאב 1: סקירה כללית (הקיים) ===
    with tab1:
        # מדדי על
        total_revenue = df_filtered['sales_amount'].sum()
        total_orders = len(df_filtered)
        unique_customers = df_filtered['customer_name'].nunique()
        unique_agents = df_filtered['agent'].nunique()

        kpi1, kpi2, kpi3, kpi4 = st.columns(4)
        kpi1.metric("סה\"כ הכנסות", f"₪{total_revenue:,.0f}")
        kpi2.metric("מספר עסקאות", f"{total_orders:,}")
        kpi3.metric("לקוחות פעילים", f"{unique_customers:,}")
        kpi4.metric("סוכנים פעילים", f"{unique_agents}")

        st.markdown("---")

        # ניתוח לקוחות (Pareto)
        st.subheader("🏆 הלקוחות המובילים (Top 10)")

        customer_sales = df_filtered.groupby('customer_name')['sales_amount'].sum().sort_values(
            ascending=False).reset_index()
        customer_sales['percent'] = (customer_sales['sales_amount'] / total_revenue) * 100

        col_chart, col_table = st.columns([2, 1])

        with col_chart:
            fig_cust = px.bar(customer_sales.head(10), x='customer_name', y='sales_amount',
                              text='sales_amount', title="10 הלקוחות הגדולים ביותר",
                              color='sales_amount', color_continuous_scale='Viridis')
            fig_cust.update_traces(texttemplate='₪%{text:,.0f}', textposition='outside')
            fig_cust.update_layout(xaxis_title="לקוח", yaxis_title="הכנסות")
            st.plotly_chart(fig_cust, use_container_width=True)

        with col_table:
            st.write("📋 **טבלת מובילים**")
            st.dataframe(customer_sales.head(10).style.format({'sales_amount': '₪{:,.0f}', 'percent': '{:.1f}%'}),
                         use_container_width=True)

        st.markdown("---")

        # ניתוח סוכנים
        if 'agent' in df_filtered.columns:
            st.subheader("💼 ביצועי סוכנים")

            agent_sales = df_filtered.groupby('agent')['sales_amount'].sum().sort_values(ascending=False).reset_index()

            # גרף פאי סוכנים
            col_agent1, col_agent2 = st.columns(2)

            with col_agent1:
                fig_agent = px.pie(agent_sales, names='agent', values='sales_amount', title="נתח מכירות לפי סוכן", hole=0.4)
                st.plotly_chart(fig_agent, use_container_width=True)

            with col_agent2:
                st.write("📊 **השוואת סוכנים**")
                # חישוב ממוצע עסקה לסוכן
                agent_avg = df_filtered.groupby('agent')['sales_amount'].mean().reset_index()
                agent_stats = pd.merge(agent_sales, agent_avg, on='agent')
                agent_stats.columns = ['סוכן', 'סה"כ מכירות', 'ממוצע לעסקה']

                st.dataframe(agent_stats.style.format({'סה"כ מכירות': '₪{:,.0f}', 'ממוצע לעסקה': '₪{:,.0f}'})
                             .background_gradient(cmap='Blues'), use_container_width=True)

    # === טאב 2: ניתוח RFM ===
    with tab2:
        st.markdown("### 🧠 פילוח לקוחות חכם (RFM Analysis)")
        st.info("""
        **מה זה RFM?** שיטה לדירוג לקוחות לפי שלושה פרמטרים:
        1. **Recency (מתי קנו לאחרונה):** ככל שהתאריך קרוב יותר, הציון גבוה יותר.
        2. **Frequency (תדירות):** כמה פעמים קנו.
        3. **Monetary (כסף):** כמה כסף הוציאו בסה"כ.
        """)

        # הכנת הדאטה ל-RFM
        # אנו משתמשים בכל הדאטה ההיסטורי לחישוב מדויק של Recency, לא רק מה שנבחר בפילטר
        # אבל אם המשתמש רוצה לנתח תקופה ספציפית, אפשר להשתמש ב-df_filtered.
        # לרוב ב-RFM נהוג להסתכל על תמונת מצב עדכנית (Recency מהיום).
        
        now = pd.Timestamp.now()
        
        # קיבוץ לפי לקוח
        rfm = df_filtered.groupby('customer_name').agg({
            'date_obj': lambda x: (now - x.max()).days, # Recency: ימים מאז הקניה האחרונה
            'document_ref': 'count',                    # Frequency: מספר עסקאות
            'sales_amount': 'sum'                       # Monetary: סה"כ כסף
        }).reset_index()

        rfm.columns = ['customer_name', 'Recency', 'Frequency', 'Monetary']
        
        # סינון לקוחות עם ערכים חיוביים בלבד (למניעת עיוותים מהחזרות)
        rfm = rfm[rfm['Monetary'] > 0]

        if rfm.empty:
            st.warning("אין מספיק נתונים לביצוע ניתוח RFM.")
        else:
            # דירוג (1-5) לכל פרמטר
            # Recency: נמוך זה טוב (קנה לאחרונה) -> לכן ה-label הפוך
            rfm['R_Score'] = pd.qcut(rfm['Recency'], 5, labels=[5, 4, 3, 2, 1], duplicates='drop')
            # Frequency: גבוה זה טוב
            # שימוש ב-rank(method='first') כדי למנוע בעיות עם ערכים כפולים רבים (כמו הרבה לקוחות עם קניה אחת)
            rfm['F_Score'] = pd.qcut(rfm['Frequency'].rank(method='first'), 5, labels=[1, 2, 3, 4, 5])
            # Monetary: גבוה זה טוב
            rfm['M_Score'] = pd.qcut(rfm['Monetary'], 5, labels=[1, 2, 3, 4, 5])

            # המרה למספרים
            rfm['R_Score'] = rfm['R_Score'].astype(int)
            rfm['F_Score'] = rfm['F_Score'].astype(int)
            rfm['M_Score'] = rfm['M_Score'].astype(int)

            # ציון משוקלל (RFM Score)
            # נהוג לתת משקל ל-R ול-F. כאן נעשה ממוצע פשוט או שרשור
            rfm['RFM_Score'] = rfm['R_Score'].astype(str) + rfm['F_Score'].astype(str) + rfm['M_Score'].astype(str)

            # סגמנטציה (חוקים עסקיים)
            def segment_customer(row):
                r = row['R_Score']
                f = row['F_Score']
                m = row['M_Score']
                
                # ממוצע F ו-M נותן אינדיקציה לערך הלקוח
                fm_score = (f + m) / 2

                if r >= 4 and fm_score >= 4:
                    return 'Champions 🥇' # קנו לאחרונה, קונים הרבה ובהרבה כסף
                elif r >= 3 and fm_score >= 3:
                    return 'Loyal Customers 💎' # לקוחות נאמנים וטובים
                elif r >= 4 and fm_score < 3:
                    return 'New / Promising 🌱' # קנו לאחרונה אבל עדיין לא הרבה
                elif r <= 2 and fm_score >= 4:
                    return 'At Risk ⚠️' # היו לקוחות מעולים אבל נעלמו (חשוב מאוד!)
                elif r <= 2 and fm_score >= 2:
                    return 'Hibernating 💤' # רדומים
                else:
                    return 'Lost / Low Value 🔻'

            rfm['Segment'] = rfm.apply(segment_customer, axis=1)

            # --- ויזואליזציה ---
            
            # 1. Treemap - תמונת מצב של הסגמנטים
            st.subheader("🗺️ מפת הלקוחות")
            
            segment_counts = rfm['Segment'].value_counts().reset_index()
            segment_counts.columns = ['Segment', 'Count']
            
            # הוספת צבעים מותאמים אישית
            color_map = {
                'Champions 🥇': '#2ecc71',      # ירוק
                'Loyal Customers 💎': '#3498db', # כחול
                'New / Promising 🌱': '#f1c40f', # צהוב
                'At Risk ⚠️': '#e74c3c',        # אדום (דחוף!)
                'Hibernating 💤': '#95a5a6',    # אפור
                'Lost / Low Value 🔻': '#34495e' # כהה
            }

            fig_tree = px.treemap(segment_counts, path=['Segment'], values='Count',
                                  title='התפלגות הלקוחות לפי סגמנטים',
                                  color='Segment',
                                  color_discrete_map=color_map)
            fig_tree.update_layout(margin=dict(t=50, l=25, r=25, b=25))
            st.plotly_chart(fig_tree, use_container_width=True)

            # 2. טבלת עבודה וסינון
            st.subheader("📋 רשימת לקוחות לעבודה")
            
            # פילטר לסגמנט
            selected_segment = st.selectbox("סנן לפי סגמנט:", ['הכל'] + sorted(list(rfm['Segment'].unique())))
            
            if selected_segment != 'הכל':
                rfm_display = rfm[rfm['Segment'] == selected_segment]
            else:
                rfm_display = rfm

            # פונקציה לצביעת התאים
            def highlight_segment(val):
                color = color_map.get(val, '')
                return f'background-color: {color}'

            # תצוגה יפה
            st.dataframe(
                rfm_display[['customer_name', 'Segment', 'Recency', 'Frequency', 'Monetary', 'R_Score', 'F_Score', 'M_Score']]
                .sort_values('Monetary', ascending=False)
                .style.format({
                    'Monetary': '₪{:,.0f}',
                    'Recency': '{:.0f} ימים',
                    'Frequency': '{:,.0f}'
                })
                .background_gradient(subset=['Monetary'], cmap='Greens')
                .applymap(highlight_segment, subset=['Segment']),
                use_container_width=True,
                column_config={
                    "customer_name": "שם לקוח",
                    "Segment": "סיווג",
                    "Recency": "ימים מאז רכישה אחרונה",
                    "Frequency": "מספר עסקאות",
                    "Monetary": "סה\"כ רכישות",
                    "R_Score": "ציון חדשנות",
                    "F_Score": "ציון תדירות",
                    "M_Score": "ציון כספי"
                },
                hide_index=True
            )

            # כפתור להורדה
            csv = rfm_display.to_csv(index=False).encode('utf-8-sig')
            st.download_button(
                label="📥 הורד רשימה לאקסל",
                data=csv,
                file_name=f'rfm_analysis_{selected_segment}.csv',
                mime='text/csv',
            )