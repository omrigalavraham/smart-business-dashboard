import streamlit as st
import pandas as pd
import hashlib
import json
from sqlalchemy import create_engine, inspect, text
from streamlit_option_menu import option_menu
import page_functions
from data_handler import load_and_clean_data
from ai_mapper import get_ai_column_mapping
from dotenv import load_dotenv

# ✅ ייבואים נוספים לאנימציה (מקורי)
from streamlit_lottie import st_lottie
import time


# --- פונקציה לטעינת אנימציה ---
@st.cache_data
def load_lottiefile(filepath: str):
    try:
        with open(filepath, "r", encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        return None


# --- הגדרות ראשוניות ---
load_dotenv()

# ✅ אנימציית טעינה - הקוד המקורי שלך בדיוק!
if 'app_initialized' not in st.session_state:
    st.session_state.app_initialized = False

if not st.session_state.app_initialized:
    loading_placeholder = st.empty()

    with loading_placeholder.container():
        # ✅ שחזור ה-CSS המקורי שלך עם המיקומים המדויקים
        st.markdown("""
            <style>
            .centered-container {
                display: flex;
                flex-direction: column;
                justify-content: center;
                align-items: center;
                height: 100vh;
                margin-top: -100px;
            }
            </style>
        """, unsafe_allow_html=True)

        try:
            lottie_animation = load_lottiefile("Dashboard.json")

            # משתנים למיקום (מקורי)
            vertical_position = 100
            horizontal_position = 50
            animation_size = 500

            st.markdown(f"""
                <style>
                header {{visibility: hidden;}}

                .main .block-container {{
                    display: flex;
                    flex-direction: column;
                    justify-content: center;
                    align-items: center;
                    min-height: 100vh;
                    padding-top: 0;
                    margin-top: {vertical_position}px;
                }}

                div[data-testid="stVerticalBlock"] {{
                    display: flex;
                    justify-content: center;
                    align-items: center;
                    transform: translateX({horizontal_position}px);
                }}

                /* 🔥 כיתוב בשכבה עליונה - שחזור האפקט */
                @keyframes glow-breathe {{
                    0%, 100% {{
                        text-shadow: 
                            0 0 5px rgba(31, 119, 180, 0.5),
                            0 0 10px rgba(31, 119, 180, 0.4),
                            0 0 15px rgba(31, 119, 180, 0.3),
                            0 0 20px rgba(31, 119, 180, 0.2);
                        color: #1f77b4;
                    }}
                    50% {{
                        text-shadow: 
                            0 0 10px rgba(100, 181, 246, 0.8),
                            0 0 20px rgba(100, 181, 246, 0.6),
                            0 0 30px rgba(100, 181, 246, 0.4),
                            0 0 40px rgba(100, 181, 246, 0.2);
                        color: #64b5f6;
                    }}
                }}

                @keyframes float {{
                    0%, 100% {{ transform: translateY(0px); }}
                    50% {{ transform: translateY(-10px); }}
                }}

                .beautiful-loading {{
                    position: fixed;           /* 👈 מיקום קבוע */
                    top: 80%;                  /* 👈 מיקום אנכי מקורי */
                    left: 16%;                 /* 👈 מיקום אופקי מקורי */
                    transform: translateX(-50%); /* 👈 מרכז אופקית */
                    z-index: 9999;             /* 👈 שכבה עליונה ביותר! */
                    text-align: center;
                    font-size: 2.2em;
                    font-weight: 600;
                    animation: 
                        glow-breathe 2.5s ease-in-out infinite,
                        float 3s ease-in-out infinite;
                    letter-spacing: 2px;
                    pointer-events: none;      /* 👈 לא יפריע ללחיצות */
                }}
                </style>
            """, unsafe_allow_html=True)

            # האנימציה
            if lottie_animation:
                st_lottie(
                    lottie_animation,
                    speed=1,
                    reverse=False,
                    loop=True,
                    quality="high",
                    height=animation_size,
                    width=animation_size,
                    key="initial_loading"
                )

        except FileNotFoundError:
            st.info("טוען...")

        # ✅ הכיתוב בשכבה עליונה - תמיד מעל הכל!
        st.markdown("""
            <h2 class='beautiful-loading'>...מאתחל דשבורד</h2>
        """, unsafe_allow_html=True)

    # סימולציה של טעינה ראשונית
    time.sleep(2.5)

    st.session_state.app_initialized = True
    loading_placeholder.empty()
    st.rerun()


# ✅ המשך הקוד הרגיל (עם הלוגיקה החדשה)
@st.cache_resource
def get_cached_agent(_df_hash):
    from ai_agent import create_agent
    df_full = st.session_state.get('df_full')
    if df_full is None: return None
    return create_agent(df_full)


st.set_page_config(page_title="Smart Business Dashboard", layout="wide", initial_sidebar_state="expanded")

# --- עמודות חובה (מותאם לטרנזקציות) ---
REQUIRED_COLUMNS = {
    "product_id": "מזהה מוצר (חובה)",
    "product_name": "שם מוצר",
    "transaction_date": "תאריך עסקה (חובה)",
    "quantity": "כמות",
    "sales_amount": "סכום מכירה (ערך בש\"ח)",
    "customer_name": "שם לקוח",
    "agent": "סוכן",
    "document_ref": "אסמכתא"
}

# --- רשימת הדפים ---
ALL_PAGES = [
    "סקירה כללית",
    "ניתוח מכירות",
    "ניתוח רווחיות",
    "ניתוח מלאי",
    "ניתוח תנועה (Turnover)",
    "ניתוח סימולציה (Simulation)",
    "זיהוי חריגים (Anomalies)",
    "ניתוח לקוחות וסוכנים",
    "צ'אט AI",
    "חיזוי ביקוש",
]

ICONS = [
    'bar-chart-line', 'cart4', 'currency-dollar', 'boxes', 'arrow-repeat', 'cpu', 'exclamation-triangle', 'people-fill', 'chat-dots', 'graph-up-arrow'
]

PAGE_ICON_MAP = dict(zip(ALL_PAGES, ICONS))
CACHE_FILE = "mapping_cache.json"


# --- פונקציות עזר ---
def load_cache():
    try:
        with open(CACHE_FILE, 'r', encoding='utf-8') as f:
            return json.load(f)
    except:
        return {}


def save_cache():
    if 'cache' in st.session_state:
        with open(CACHE_FILE, 'w', encoding='utf-8') as f:
            json.dump(st.session_state.cache, f, indent=4, ensure_ascii=False)


def compute_file_hash(uploaded_file):
    uploaded_file.seek(0)
    file_hash = hashlib.md5(uploaded_file.read()).hexdigest()
    uploaded_file.seek(0)
    return file_hash


def find_header_row(file_path_or_buffer, file_type='excel'):
    """
    מנסה לזהות את שורת הכותרת בקובץ ע"י סריקת השורות הראשונות.
    הלוגיקה המעודכנת נותנת עדיפות לשורות שיש בהן טקסט (String) ולא מספרים,
    כי כותרות הן לרוב טקסטואליות.
    """
    try:
        # קריאת כמות קטנה של שורות ללא כותרת
        if file_type == 'csv':
            df_preview = pd.read_csv(file_path_or_buffer, header=None, nrows=20, encoding_errors='ignore')
        else:
            df_preview = pd.read_excel(file_path_or_buffer, header=None, nrows=20)
        
        best_header_idx = 0
        max_score = -1
        
        for idx, row in df_preview.iterrows():
            # חישוב נתונים על השורה
            val_counts = row.count() # כמה תאים לא ריקים
            
            # אם השורה כמעט ריקה, נדלג
            if val_counts < 2:
                continue
                
            # כמה תאים הם טקסט (str) - בדרך כלל כותרות הן טקסט
            str_count = sum(1 for x in row if isinstance(x, str) and len(x.strip()) > 0)
            
            # ניקוד: משקל גבוה לטקסט, משקל נמוך לסתם תאים מלאים
            # (כדי להעדיף שורת כותרת על פני שורת דאטה מלאה במספרים)
            score = (str_count * 2) + val_counts
            
            if score > max_score:
                max_score = score
                best_header_idx = idx
                
        return best_header_idx
    except Exception as e:
        # במקרה של שגיאה נחזיר 0 כברירת מחדל
        print(f"Error finding header: {e}")
        return 0


def reset_page_filters():
    keys_to_preserve = ['app_initialized', 'cache', 'raw_data_source', 'inventory_source', 'source_type',
                        'file_hash', 'df_full', 'df_transactions', 'current_step', 'db_engine', 'db_tables']
    for key in list(st.session_state.keys()):
        if key not in keys_to_preserve and not key.startswith('__'):
            del st.session_state[key]


# --- שלב 1: בחירת מקור נתונים ---
def display_data_source_selector():
    st.title("🎯 טעינת נתונים")

    data_source = st.radio(
        "בחר את סוג המקור:",
        ["📁 העלאת קבצים (מכירות + מלאי)", "🔗 מיזוג שני קבצים (Merge)", "💾 מסד נתונים (SQL)"],
        index=0
    )

    # --- אופציה 1: קבצים (רגיל + החדש) ---
    if data_source == "📁 העלאת קבצים (מכירות + מלאי)":
        st.markdown("### העלאת קבצי עבודה")
        st.info("💡 המערכת תומכת בחישוב רווחיות! ניתן להעלות קובץ מכירות בלבד, או להוסיף קובץ עלויות.")

        col1, col2 = st.columns(2)
        with col1:
            st.markdown("#### 1. קובץ מכירות (חובה)")
            sales_file = st.file_uploader("בחר קובץ מכירות (כותרות בשורה 1)", type=['csv', 'xlsx'], key="sales")

        with col2:
            st.markdown("#### 2. קובץ מלאי ועלויות (אופציונלי)")
            inventory_file = st.file_uploader("בחר קובץ עלויות", type=['csv', 'xlsx'], key="inv")

        if sales_file and st.button("המשך וטען נתונים", type="primary"):
            st.session_state.raw_data_source = sales_file
            st.session_state.inventory_source = inventory_file
            st.session_state.source_type = 'single_file'
            st.session_state.current_step = 'check_cache'
            st.rerun()

    # --- אופציה 2: מיזוג קבצים (הישן) ---
    elif data_source == "🔗 מיזוג שני קבצים (Merge)":
        st.info("📌 העלה שני קבצים ואחד אותם על בסיס עמודת מפתח משותפת")
        col1, col2 = st.columns(2)
        with col1:
            file_main = st.file_uploader("קובץ ראשי", type=['csv', 'xlsx', 'xls'], key='main')
        with col2:
            file_enrich = st.file_uploader("קובץ להעשרה", type=['csv', 'xlsx', 'xls'], key='enrich')

        if file_main and file_enrich and st.button("המשך להגדרת החיבור"):
            st.session_state.file_main_obj = file_main
            st.session_state.file_enrich_obj = file_enrich
            st.session_state.source_type = 'join_files'
            st.session_state.current_step = 'setup_join'
            st.rerun()

    # --- אופציה 3: SQL (הישן שחזר) ---
    else:  # SQL Database
        st.info("🔌 התחבר למסד נתונים SQL ובחר טבלה לניתוח")
        with st.form("db_connection_form"):
            db_type = st.selectbox("סוג מסד נתונים:", ["PostgreSQL", "MySQL", "SQL Server"])
            col1, col2 = st.columns(2)
            with col1:
                host = st.text_input("כתובת שרת (Host):", value="localhost")
                database = st.text_input("שם מסד נתונים:")
            with col2:
                port = st.number_input("Port:", value=5432 if db_type == "PostgreSQL" else 3306, step=1)
                username = st.text_input("שם משתמש:")
            password = st.text_input("סיסמה:", type="password")
            connect_button = st.form_submit_button("התחבר")

        if connect_button:
            try:
                if db_type == "PostgreSQL":
                    engine = create_engine(f'postgresql://{username}:{password}@{host}:{port}/{database}')
                elif db_type == "MySQL":
                    engine = create_engine(f'mysql+pymysql://{username}:{password}@{host}:{port}/{database}')
                else:
                    engine = create_engine(
                        f'mssql+pyodbc://{username}:{password}@{host}:{port}/{database}?driver=ODBC+Driver+17+for+SQL+Server')

                inspector = inspect(engine)
                tables = inspector.get_table_names()

                if tables:
                    st.success(f"✅ התחברות הצליחה! נמצאו {len(tables)} טבלאות.")
                    st.session_state.db_engine = engine
                    st.session_state.db_tables = tables
                    st.session_state.current_step = 'select_table'
                    st.rerun()
                else:
                    st.warning("לא נמצאו טבלאות במסד הנתונים.")
            except Exception as e:
                st.error(f"שגיאה בהתחברות: {e}")


# --- שלב בחירת טבלה (עבור SQL) ---
def display_table_selector():
    st.title("בחר טבלה")
    engine = st.session_state.db_engine
    tables = st.session_state.db_tables

    selected_table = st.selectbox("בחר טבלה לניתוח:", tables)

    if st.button("טען נתונים מהטבלה"):
        with st.spinner(f"טוען נתונים מטבלת {selected_table}..."):
            try:
                query = f'SELECT * FROM "{selected_table}"'
                df = pd.read_sql(query, engine)
                st.session_state.raw_data_source = df
                st.session_state.source_type = 'sql_table'
                st.session_state.current_step = 'check_cache'
                st.success(f"✅ נטענו {len(df)} שורות מהטבלה.")
                st.rerun()
            except Exception as e:
                st.error(f"שגיאה בטעינת הנתונים: {e}")


# --- שלב הגדרת מיזוג (עבור Merge) ---
def display_join_setup():
    st.header("הגדרת החיבור בין הקבצים")
    st.warning("מודול המיזוג הישן - מומלץ להשתמש באופציה הראשונה (קבצים) אם אפשר")
    if st.button("חזור להתחלה"):
        st.session_state.current_step = 'start'
        st.rerun()


# --- שלב 2: בדיקת מטמון ---
def display_check_cache():
    raw_data = st.session_state.raw_data_source

    if isinstance(raw_data, pd.DataFrame):
        data_hash = hashlib.md5(pd.util.hash_pandas_object(raw_data).values).hexdigest()
    else:
        file_hash = compute_file_hash(raw_data)
        data_hash = file_hash
        st.session_state.file_hash = data_hash

    cache = st.session_state.cache
    if file_hash in cache and 'mapping' in cache[file_hash]:
        st.session_state.current_step = 'ask_cache_or_new'
        st.rerun()
    else:
        st.session_state.current_step = 'mapping'
        st.rerun()


# --- שלב 3: שאלה על מיפוי קיים ---
def display_ask_cache_or_new():
    st.info("💡 זיהינו מיפוי שמור עבור קובץ המכירות הזה.")
    col1, col2 = st.columns(2)
    with col1:
        if st.button("👈 טען עם המיפוי השמור"):
            with st.spinner('מעבד נתונים...'):
                cache = st.session_state.cache
                column_mapping = cache[st.session_state.file_hash]['mapping']

                # קריאת קובץ מכירות (עם דילוג על 2 שורות לקבצים, או ישירות ל-SQL)
                # קריאת קובץ מכירות (עם זיהוי כותרות חכם)
                raw_sales = st.session_state.raw_data_source
                if isinstance(raw_sales, pd.DataFrame):
                    df_sales = raw_sales
                st.subheader("📂 1. טעינת קבצי נתונים")

            col1, col2 = st.columns(2)
            with col1:
                uploaded_sales_file = st.file_uploader("📥 קובץ מכירות (Sales)", type=['csv', 'xlsx'])
            with col2:
                uploaded_inv_file = st.file_uploader("📥 קובץ מלאי/עלויות (Inventory)", type=['csv', 'xlsx'])

            # --- זיהוי אוטומטי של שורת כותרת ---
            suggested_idx_sales = 0
            if uploaded_sales_file:
                uploaded_sales_file.seek(0)
                ft_sales = 'csv' if uploaded_sales_file.name.endswith('csv') else 'excel'
                suggested_idx_sales = find_header_row(uploaded_sales_file, ft_sales)
                uploaded_sales_file.seek(0)

            suggested_idx_inv = 0
            if uploaded_inv_file:
                uploaded_inv_file.seek(0)
                ft_inv = 'csv' if uploaded_inv_file.name.endswith('csv') else 'excel'
                suggested_idx_inv = find_header_row(uploaded_inv_file, ft_inv)
                uploaded_inv_file.seek(0)

            # הגדרות מתקדמות לטעינה (עם ברירת מחדל חכמה)
            with st.expander("⚙️ הגדרות טעינה מתקדמות (כותרות ושורות)", expanded=False):
                st.caption("המערכת מנסה לזהות את שורת הכותרת אוטומטית. אם הנתונים לא נראים טוב, שנה את המספר כאן.")
                c_head1, c_head2 = st.columns(2)
                with c_head1:
                    header_idx_sales = st.number_input("שורה כותרת - מכירות", min_value=0, max_value=20, value=suggested_idx_sales, help="0 = שורה ראשונה.")
                with c_head2:
                    header_idx_inv = st.number_input("שורה כותרת - מלאי", min_value=0, max_value=20, value=suggested_idx_inv, help="0 = שורה ראשונה.")

            if uploaded_sales_file:
                # טעינת קובץ המכירות
                file_type_sales = uploaded_sales_file.name.split('.')[-1]
                try:
                    uploaded_sales_file.seek(0)
                    if file_type_sales == 'csv':
                        df_sales_raw = pd.read_csv(uploaded_sales_file, header=header_idx_sales, encoding_errors='ignore')
                    else:
                        df_sales_raw = pd.read_excel(uploaded_sales_file, header=header_idx_sales)
                except Exception as e:
                    st.error(f"שגיאה בטעינת קובץ מכירות: {e}")
                    st.stop()
            else:
                df_sales_raw = None

            if uploaded_inv_file:
                # טעינת קובץ מלאי
                file_type_inv = uploaded_inv_file.name.split('.')[-1]
                try:
                    uploaded_inv_file.seek(0)
                    if file_type_inv == 'csv':
                         df_inv_raw = pd.read_csv(uploaded_inv_file, header=header_idx_inv, encoding_errors='ignore')
                    else:
                        df_inv_raw = pd.read_excel(uploaded_inv_file, header=header_idx_inv)
                except Exception as e:
                    st.error(f"שגיאה בטעינת קובץ מלאי: {e}")
                    st.stop()
            else:
                df_inv_raw = None

                # שליפת מיפוי מלאי מהקאש אם קיים (אופציונלי - כרגע לא נשמר שם)
                # לבינתיים נשלח None או נשדרג את הקאש במקום אחר
                inventory_mapping = cache[st.session_state.file_hash].get('inventory_mapping', None)

                # מיזוג ראשוני
                df_merged = load_and_clean_data(df_sales_raw, df_inv_raw, column_mapping, inventory_mapping)

                if df_merged is not None:
                    reset_page_filters() # Moved here to ensure filters are reset only after successful load
                    st.session_state['df_full'] = df_merged
                    st.success("✅ הנתונים טופלו ואוחדו בהצלחה!")
                    
                    # --- בדיקת שפיות נתונים (Sanity Check) ---
                    total_rev = df_merged['total_sales_value'].sum()
                    total_prof = df_merged['total_profit'].sum()
                    
                    # אם יש הפסד לא סביר או עלויות עתק
                    if total_prof < -total_rev or total_rev == 0:
                        st.error(f"⚠️ **זוהתה חריגה בנתונים:** רווח כולל שלילי חריג (₪{total_prof:,.0f}).")
                        
                        with st.expander("🔍 לחץ כאן לניתוח הבעיה (Data Debugger)", expanded=True):
                            st.write("נראה שיש בעיה במיפוי העמודות. הנה החשודים המרכזיים:")
                            
                            # שליפת הטרנזקציות לבדיקה
                            df_debug = st.session_state.get('df_transactions')
                            if df_debug is not None:
                                col1, col2 = st.columns(2)
                                
                                # בדיקת כמויות
                                avg_qty = df_debug['quantity'].mean()
                                max_qty = df_debug['quantity'].max()
                                with col1:
                                    st.metric("ממוצע כמות לעסקה", f"{avg_qty:,.1f}")
                                    st.metric("כמות מקסימלית", f"{max_qty:,.0f}")
                                    if avg_qty > 1000:
                                        st.warning("⚠️ ממוצע כמויות גבוה מאוד (>1000). האם מיפית את הברקוד לעמודת הכמות?")
                                
                                # בדיקת עלויות
                                avg_cost = df_debug['unit_cost'].mean()
                                max_cost = df_debug['unit_cost'].max()
                                with col2:
                                    st.metric("ממוצע עלות יחידה", f"₪{avg_cost:,.2f}")
                                    st.metric("עלות יחידה מקסימלית", f"₪{max_cost:,.2f}")
                                    if avg_cost > 10000:
                                        st.warning("⚠️ עלות יחידה ממוצעת גבוהה מאוד. האם מיפית את ערך המלאי הכולל לעמודת המחיר?")

                                st.markdown("### 🏆 5 המוצרים עם 'עלות המכר' הגבוהה ביותר")
                                st.markdown("אם המוצרים האלו גורמים להפסד, בדוק את נתוני העלות והכמות שלהם:")
                                
                                bad_products = df_merged.sort_values('total_profit', ascending=True).head(5)
                                st.dataframe(bad_products[['product_id', 'product_name', 'total_sales_value', 'total_profit', 'total_sales', 'stock_balance']].style.format({
                                    'total_sales_value': '₪{:,.0f}', 
                                    'total_profit': '₪{:,.0f}',
                                    'total_sales': '{:,.0f}'
                                }))
                                
                                st.warning("המלצה: טען מחדש את הקבצים ובדוק היטב שמיפית את העמודות הנכונות (כמות מול ברקוד, מחיר יחידה מול ערך כולל).")
                    # -------------------------------------------
                    st.session_state.current_step = 'compatibility_report'
                    st.rerun()
    with col2:
        if st.button("🧠 מיפוי חדש"):
            st.session_state.current_step = 'mapping'
            st.rerun()


# --- שלב 5: דוח תאימות ---
def display_compatibility_report():
    st.title("✅ הנתונים מוכנים!")
    df_full = st.session_state.get('df_full')
    df_trans = st.session_state.get('df_transactions')

    c1, c2, c3 = st.columns(3)
    c1.metric("מוצרים", len(df_full) if df_full is not None else 0)
    c2.metric("עסקאות", len(df_trans) if df_trans is not None else 0)

    # --- דוח איכות נתונים (חדש!) ---
    st.markdown("##### 📊 דוח איכות נתונים")
    dq1, dq2, dq3 = st.columns(3)
    
    invalid_sales = 0
    if df_trans is not None and 'sales_amount' in df_trans:
        invalid_sales = df_trans[df_trans['sales_amount'] == 0].shape[0]
        
    missing_dates = 0
    if df_trans is not None and 'date_obj' in df_trans:
        # ספירה של שורות שנזרקו בגלל תאריך חסר (אנחנו לא באמת שומרים אותן כרגע אז זה 0, אבל הכנה לעתיד)
        pass 

    dq1.metric("עסקאות בערך 0", invalid_sales, delta=-invalid_sales if invalid_sales > 0 else None, delta_color="inverse")
    
    if invalid_sales > 0:
        st.warning(f"⚠️ שים לב: ל-{invalid_sales} עסקאות יש סכום מכירה 0. ייתכן שיש בעיה בפורמט המספרים בקובץ המקור (למשל פורמט לא נתמך).")

    profit_ok = False
    if df_full is not None and 'total_profit' in df_full.columns:
        profit_ok = df_full['total_profit'].sum() != 0
    c3.metric("חישוב רווחיות", "פעיל ✅" if profit_ok else "לא פעיל ❌")

    if st.button("🚀 כנס לדשבורד", type="primary"):
        st.session_state.current_step = 'dashboard_ready'
        st.rerun()


# --- שלב 4: מיפוי ---
def display_mapping_ui():
    st.title("🗺️ מיפוי עמודות")
    
    # --- 1. מיפוי מכירות ---
    st.header("1. קובץ מכירות")
    raw_sales = st.session_state.raw_data_source
    df_sales_raw = None

    if isinstance(raw_sales, pd.DataFrame):
        df_sales_raw = raw_sales
    else:
        raw_sales.seek(0)
        try:
            file_type = 'csv' if raw_sales.name.endswith('.csv') else 'excel'
            
            # זיהוי אוטומטי של שורת הכותרת
            header_idx = find_header_row(raw_sales, file_type)
            raw_sales.seek(0)
            
            if file_type == 'csv':
                df_sales_raw = pd.read_csv(raw_sales, header=header_idx, encoding_errors='ignore')
            else:
                df_sales_raw = pd.read_excel(raw_sales, header=header_idx)
                
            if header_idx > 0:
                st.info(f"💡 זיהינו שהטבלה מתחילה בשורה {header_idx + 1}. טענו משם.")
                
        except Exception as e:
            st.error(f"שגיאה בטעינת קובץ המכירות: {e}")

    sales_mapping = {}
    if df_sales_raw is not None:
        # ניקוי עמודות מכירות
        df_sales_raw.columns = [str(col).replace('_x000D_', '').replace('\n', '').strip() for col in df_sales_raw.columns]
        sales_cols = df_sales_raw.columns.tolist()
        
        # --- תצוגת אימות לקובץ (חדש!) ---
        st.markdown("##### 🕵️‍♂️ בדיקת תקינות קובץ")
        c1, c2, c3 = st.columns(3)
        c1.metric("שורות שנקראו", f"{len(df_sales_raw):,}")
        c2.metric("מספר עמודות", len(sales_cols))
        
        # ניסיון לזהות תאריך אחרון כדי להוכיח למשתמש שהקובץ עדכני
        try:
            date_col_candidates = [c for c in sales_cols if 'date' in c.lower() or 'תאריך' in c]
            if date_col_candidates:
                best_date_col = date_col_candidates[0]
                # המרה זריזה לבדיקה
                temp_dates = pd.to_datetime(df_sales_raw[best_date_col], dayfirst=True, errors='coerce')
                max_date = temp_dates.max()
                if pd.notna(max_date):
                    c3.metric("📅 תאריך עסקה אחרון", max_date.strftime('%d/%m/%Y'))
        except:
            pass
        
        st.dataframe(df_sales_raw.head(3), use_container_width=True)
        # ---------------------------------------------

        with st.spinner("AI מנתח מבנה קובץ מכירות..."):
            ai_sales_mapping = get_ai_column_mapping(REQUIRED_COLUMNS, sales_cols, context="sales")

        with st.expander("הגדרת עמודות מכירות", expanded=True):
            for req, desc in REQUIRED_COLUMNS.items():
                def_val = ai_sales_mapping.get(req)
                idx = sales_cols.index(def_val) + 1 if def_val in sales_cols else 0
                sel = st.selectbox(f"{desc}", [''] + sales_cols, index=idx, key=f"m_sales_{req}")
                sales_mapping[req] = sel if sel else None

    # --- 2. מיפוי מלאי (אופציונלי) ---
    inventory_mapping = {}
    raw_inv = st.session_state.get('inventory_source')
    df_inv_raw = None
    
    REQUIRED_INVENTORY_COLUMNS = {
        "product_id": "מזהה מוצר (למיזוג)",
        "stock_balance": "יתרת מלאי",
        "purchase_price": "מחיר קנייה / עלות יחידה",
        "min_order_qty": "כמות הזמנה מינימלית"
    }

    if raw_inv:
        st.markdown("---")
        st.header("2. קובץ מלאי ועלויות")
        raw_inv.seek(0)
        try:
            file_type_inv = 'csv' if raw_inv.name.endswith('.csv') else 'excel'
            
            # זיהוי אוטומטי של שורת הכותרת
            header_idx_inv = find_header_row(raw_inv, file_type_inv)
            raw_inv.seek(0)
            
            if file_type_inv == 'csv':
                df_inv_raw = pd.read_csv(raw_inv, header=header_idx_inv, encoding_errors='ignore')
            else:
                df_inv_raw = pd.read_excel(raw_inv, header=header_idx_inv)
                
            if header_idx_inv > 0:
                st.info(f"💡 זיהינו שהטבלה בקובץ המלאי מתחילה בשורה {header_idx_inv + 1}.")
                
        except Exception as e:
            st.error(f"שגיאה בטעינת קובץ המלאי: {e}")

        if df_inv_raw is not None:
            # ניקוי עמודות מלאי
            df_inv_raw.columns = [str(col).replace('_x000D_', '').replace('\n', '').strip() for col in df_inv_raw.columns]
            inv_cols = df_inv_raw.columns.tolist()
            
            st.dataframe(df_inv_raw.head(3), use_container_width=True)

            with st.spinner("AI מנתח מבנה קובץ מלאי..."):
                ai_inv_mapping = get_ai_column_mapping(REQUIRED_INVENTORY_COLUMNS, inv_cols, context="inventory")
            
            with st.expander("הגדרת עמודות מלאי", expanded=True):
                for req, desc in REQUIRED_INVENTORY_COLUMNS.items():
                    def_val = ai_inv_mapping.get(req)
                    idx = inv_cols.index(def_val) + 1 if def_val in inv_cols else 0
                    sel = st.selectbox(f"{desc}", [''] + inv_cols, index=idx, key=f"m_inv_{req}")
                    inventory_mapping[req] = sel if sel else None
                
                # --- תמיכה בריבוי עמודות עלות (היסטוריה) ---
                st.markdown("##### 📅 עלויות היסטוריות (אופציונלי)")
                st.caption("בחר את כל העמודות שמכילות מחירי קניה לפי שנים (למשל: Price 2020, Cost 2021). המערכת תזהה את השנה אוטומטית.")
                
                # זיהוי אוטומטי של עמודות עלות פוטנציאליות
                potential_cost_cols = []
                import re
                for col in inv_cols:
                    if re.search(r'20\d{2}', col) and ('cost' in col.lower() or 'price' in col.lower() or 'עלות' in col or 'מחיר' in col):
                        potential_cost_cols.append(col)
                
                historical_costs = st.multiselect(
                    "בחר עמודות עלות היסטוריות:",
                    options=inv_cols,
                    default=potential_cost_cols,
                    key="m_inv_hist_costs"
                )
                inventory_mapping['historical_costs'] = historical_costs

    # --- כפתור סיום ---
    st.markdown("---")
    if st.button("✅ סיים וטען נתונים", type="primary"):
        # בדיקות תקינות
        if not sales_mapping.get('product_id') or not sales_mapping.get('transaction_date'):
            st.error("חובה למפות מזהה מוצר ותאריך בקובץ המכירות!")
            return
        
        if df_inv_raw is not None and not inventory_mapping.get('product_id'):
             st.error("חובה למפות מזהה מוצר בקובץ המלאי כדי שנוכל לחבר ביניהם!")
             return

        # שמירה ועיבוד
        df_clean = load_and_clean_data(df_sales_raw, df_inv_raw, sales_mapping, inventory_mapping)
        
        if df_clean is not None:
            # שמירת Cache (מורחב)
            if 'file_hash' in st.session_state:
                cache = st.session_state.get('cache', {})
                if st.session_state.file_hash not in cache:
                    cache[st.session_state.file_hash] = {}
                
                # שים לב: אנחנו שומרים את מיפוי המכירות ב-cache כרגע
                # אם תרצה לשמור גם את מיפוי המלאי, צריך לשנות את מבנה הקאש
                cache[st.session_state.file_hash]['mapping'] = sales_mapping
                cache[st.session_state.file_hash]['inventory_mapping'] = inventory_mapping
                st.session_state.cache = cache
                save_cache()
            
            st.session_state.df_full = df_clean
            st.session_state.current_step = 'compatibility_report'
            st.rerun()


# --- שלב 6: הדשבורד הראשי ---
def display_main_dashboard():
    # שימוש ב-key מאפשר ל-Streamlit לנהל את ה-state באופן אוטומטי
    # זה פותר את בעיית ה"דאבל קליק" שנוצרת משינוי ידני של default_index
    selected_page = option_menu(
        menu_title=None, 
        options=ALL_PAGES, 
        icons=ICONS,
        default_index=0, 
        orientation="horizontal",
        key="main_navigation_menu"
    )

    st.sidebar.title("תפריט ראשי")
    if st.sidebar.button("🧹 נקה נתונים והתחל מחדש"):
        st.cache_data.clear()
        for key in list(st.session_state.keys()):
            del st.session_state[key]
        st.rerun()

    if st.sidebar.button("טען קבצים מחדש (שמור הגדרות)"):
        reset_page_filters()
        st.session_state.current_step = 'start'
        st.rerun()

    page_map = {
        "סקירה כללית": page_functions.overview_page,
        "ניתוח מכירות": page_functions.sales_analysis_page,
        "ניתוח רווחיות": page_functions.profitability_analysis_page,
        "ניתוח מלאי": page_functions.inventory_analysis_page,
        "ניתוח תנועה (Turnover)": page_functions.turnover_analysis_page,
        "ניתוח סימולציה (Simulation)": page_functions.simulation_analysis_page,
        "זיהוי חריגים (Anomalies)": page_functions.anomaly_detection_page,
        "ניתוח לקוחות וסוכנים": page_functions.customers_agents_page,
        "צ'אט AI": page_functions.ai_chat_page,
        "חיזוי ביקוש": page_functions.forecasting_page,
    }

    if selected_page in page_map:
        try:
            page_map[selected_page]()
        except Exception as e:
            st.error(f"שגיאה בטעינת הדף: {e}")


# --- מנהל המצבים ---
if 'cache' not in st.session_state: st.session_state.cache = {}  # ביטול cache - תמיד מתחיל נקי
if 'current_step' not in st.session_state: st.session_state.current_step = 'start'

steps = {
    'start': display_data_source_selector,
    'select_table': display_table_selector,
    'setup_join': display_join_setup,
    'check_cache': display_check_cache,
    'ask_cache_or_new': display_ask_cache_or_new,
    'mapping': display_mapping_ui,
    'compatibility_report': display_compatibility_report,
    'dashboard_ready': display_main_dashboard
}

steps.get(st.session_state.current_step, display_data_source_selector)()

###streamlit run app.py