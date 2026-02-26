import pandas as pd
import streamlit as st
import numpy as np
import re


def clean_numeric_series(series):
    """
    מנקה עמודה המכילה מספרים עם תווים מיוחדים (מטבעות, פסיקים וכו') וממירה למספר.
    תומך בפורמטים חשבונאיים כמו (500) למספרים שליליים.
    """
    if series.dtype == 'object':
        series = series.astype(str)
        # טיפול במספרים שליליים בסוגריים: (500) -> -500
        series = series.str.replace(r'\((\d[\d,.]*)\)', r'-\1', regex=True)
        # הסרת כל תו שאינו מספר, נקודה או מינוס
        series = series.str.replace(r'[^\d.-]', '', regex=True)

    return pd.to_numeric(series, errors='coerce').fillna(0)


def load_and_clean_data(df_sales, df_inventory, column_mapping, inventory_mapping=None):
    """
    מעבד את נתוני המכירות ומאחד עם נתוני מלאי אם קיימים.
    """
    if df_sales is None or not column_mapping:
        st.error("שגיאה: חסרים נתונים או מיפוי.")
        return None

    try:
        # --- שלב 1: ניקוי נתוני מכירות ---
        df_sales = df_sales.copy()
        original_count = len(df_sales)

        # ניקוי שמות עמודות מתווים מיוחדים
        df_sales.columns = [str(col).replace('_x000D_', '').replace('\n', '').strip() for col in df_sales.columns]

        # יצירת מיפוי נקי
        clean_mapping = {}
        for k, v in column_mapping.items():
            if v:
                clean_v = str(v).replace('_x000D_', '').replace('\n', '').strip()
                clean_mapping[k] = clean_v

        # החלפת שמות עמודות לפי המיפוי
        inv_map = {v: k for k, v in clean_mapping.items()}
        df_sales.rename(columns=inv_map, inplace=True)

        # טיפול ב-Product ID
        if 'product_id' in df_sales.columns:
            df_sales['product_id'] = df_sales['product_id'].astype(str).str.strip()
            df_sales['product_id'] = df_sales['product_id'].str.replace(r'\.0$', '', regex=True)
            df_sales['product_id'] = df_sales['product_id'].replace({'nan': 'Unknown', 'None': 'Unknown', '': 'Unknown'})

        if 'product_name' not in df_sales.columns and 'product_id' in df_sales.columns:
            df_sales['product_name'] = df_sales['product_id']

        # טיפול בתאריכים
        if 'transaction_date' in df_sales.columns:
            # Clean strings if object
            if df_sales['transaction_date'].dtype == 'object':
                df_sales['transaction_date'] = df_sales['transaction_date'].astype(str).str.replace('_x000D_', '').str.strip()
            
            # Primary parse
            df_sales['date_obj'] = pd.to_datetime(df_sales['transaction_date'], dayfirst=True, errors='coerce')
            
            # Rescue Excel Serial Dates (numeric)
            # If we have NaT and the original data might be numeric (float/int or string of numbers)
            mask_na = df_sales['date_obj'].isna()
            if mask_na.any():
                try:
                    # Try converting missing entries to numeric
                    numeric_dates = pd.to_numeric(df_sales.loc[mask_na, 'transaction_date'], errors='coerce')
                    # Keep only reasonable range (e.g. > 10000 which is 1927 onwards)
                    valid_numerics = numeric_dates[(numeric_dates > 10000) & (numeric_dates < 90000)]
                    if not valid_numerics.empty:
                        # Convert Excel serial date to datetime
                        df_sales.loc[valid_numerics.index, 'date_obj'] = pd.to_datetime(valid_numerics, unit='D', origin='1899-12-30')
                except Exception:
                    pass

            df_sales['year'] = df_sales['date_obj'].dt.year
            df_sales['month'] = df_sales['date_obj'].dt.month
            # לא מסירים שורות עם תאריך לא תקין - פשוט משאירים אותן
            df_sales['year'] = df_sales['year'].fillna(0).astype(int)
            df_sales['month'] = df_sales['month'].fillna(0).astype(int)
        else:
            st.error("שגיאה: עמודת תאריך לא מופתה כראוי.")
            return None

        # המרת מספרים
        for col in ['sales_amount', 'quantity']:
            if col in df_sales.columns:
                df_sales[col] = clean_numeric_series(df_sales[col])

        # וידוא שיש עמודת agent
        if 'agent' not in df_sales.columns:
            df_sales['agent'] = 'לא ידוע'

        # וידוא שיש עמודת agent
        if 'agent' not in df_sales.columns:
            df_sales['agent'] = 'לא ידוע'

        # --- סינון שורות סיכום (Total Rows) ---
        # מזהה שורות שמכילות "סה"כ", "Total", "Grand Total" בעמודות המפתח ומסיר אותן
        # זה קריטי כדי למנוע עיוות בגרפים
        cols_to_check = [c for c in df_sales.columns if df_sales[c].dtype == 'object']
        keywords = ['grand total', 'total', 'סה"כ', 'סיכום כללי', 'סיכום']
        
        for col in cols_to_check:
            # בדיקה גסה - אם התא מכיל אחת מהמילים
            mask = df_sales[col].astype(str).str.lower().str.contains('|'.join(keywords), na=False)
            # מוודא שאנחנו לא מוחקים מוצרים אמיתיים שסתם יש להם "Total" בשם (נדיר אבל אפשרי)
            # לכן נחמיר: רק אם זה הדבר היחיד או הדומיננטי, אבל לרוב שורות סיכום הן ברורות.
            # כאן נסיר כל שורה שמכילה את המילים הללו בעמודות מזהות
            if mask.any():
                # נניח שזה שורת סיכום רק אם ה-Product ID או Name או Date
                if col in ['product_id', 'product_name', 'transaction_date', 'customer_name']:
                     df_sales = df_sales[~mask]

        # --- שלב 2: עיבוד קובץ מלאי (אם קיים) ---
        if df_inventory is not None:
            df_inv = df_inventory.copy()
            df_inv.columns = [str(col).replace('_x000D_', '').replace('\n', '').strip() for col in df_inv.columns]

            # זיהוי עמודת מזהה
            id_col = None
            stock_col = None
            cost_col_explicit = None

            if inventory_mapping:
                clean_inv_map = {}
                for k, v in inventory_mapping.items():
                    if v:
                        clean_inv_map[k] = str(v).replace('_x000D_', '').replace('\n', '').strip()
                inv_map_reverse = {v: k for k, v in clean_inv_map.items()}
                df_inv.rename(columns=inv_map_reverse, inplace=True)

                if 'product_id' in df_inv.columns: id_col = 'product_id'
                if 'stock_balance' in df_inv.columns: stock_col = 'stock_balance'
                if 'purchase_price' in df_inv.columns: cost_col_explicit = 'purchase_price'

            if not id_col:
                id_col_candidates = [c for c in df_inv.columns if 'מס' in c or 'קוד' in c or 'מק' in c or 'id' in c.lower()]
                id_col = id_col_candidates[0] if id_col_candidates else df_inv.columns[0]

            df_inv[id_col] = df_inv[id_col].astype(str).str.strip().str.replace(r'\.0$', '', regex=True)
            df_inv.rename(columns={id_col: 'inv_product_id'}, inplace=True)
            df_inv = df_inv.drop_duplicates(subset=['inv_product_id'], keep='last')

            if not stock_col:
                stock_col = next((c for c in df_inv.columns if 'יתרה' in c or 'מלאי' in c or 'stock' in c.lower()), None)

            # כמות הזמנה מינימלית
            if 'min_order_qty' in df_inv.columns:
                df_inv['min_order_qty'] = clean_numeric_series(df_inv['min_order_qty'])
                min_qty_map = df_inv.set_index('inv_product_id')['min_order_qty'].to_dict()
                df_sales['min_order_qty'] = df_sales['product_id'].map(min_qty_map).fillna(0)
            else:
                df_sales['min_order_qty'] = 0

            # עלויות
            cost_lookup = {}
            historical_cost_cols = []
            if inventory_mapping and 'historical_costs' in inventory_mapping:
                historical_cost_cols = [str(c).replace('_x000D_', '').replace('\n', '').strip() for c in inventory_mapping['historical_costs']]

            if historical_cost_cols:
                for idx, row in df_inv.iterrows():
                    p_id = str(row['inv_product_id'])
                    for col in historical_cost_cols:
                        year_match = re.search(r'20\d{2}', col)
                        if year_match:
                            year = int(year_match.group(0))
                            val = clean_numeric_series(pd.Series([row[col]])).iloc[0]
                            cost_lookup[(p_id, year)] = float(val) if pd.notna(val) else 0
            elif cost_col_explicit:
                df_inv[cost_col_explicit] = clean_numeric_series(df_inv[cost_col_explicit])
                simple_cost_map = df_inv.set_index('inv_product_id')[cost_col_explicit].to_dict()
                df_sales['unit_cost'] = df_sales['product_id'].map(simple_cost_map).fillna(0)
            else:
                cost_cols = [c for c in df_inv.columns if 'עלות' in c or 'cost' in c.lower()]
                for idx, row in df_inv.iterrows():
                    p_id = str(row['inv_product_id'])
                    for col in cost_cols:
                        year_match = re.search(r'20\d{2}', col)
                        if year_match:
                            year = int(year_match.group(0))
                            val = clean_numeric_series(pd.Series([row[col]])).iloc[0]
                            cost_lookup[(p_id, year)] = float(val) if pd.notna(val) else 0

            if cost_lookup:
                def get_historical_cost(row):
                    p_id = str(row.get('product_id'))
                    txn_year = int(row.get('year')) if pd.notna(row.get('year')) else 0
                    if (p_id, txn_year) in cost_lookup:
                        return cost_lookup[(p_id, txn_year)]
                    elif (p_id, txn_year - 1) in cost_lookup:
                        return cost_lookup[(p_id, txn_year - 1)]
                    elif (p_id, txn_year - 2) in cost_lookup:
                        return cost_lookup[(p_id, txn_year - 2)]
                    else:
                        product_costs = {y: c for (pid, y), c in cost_lookup.items() if pid == p_id}
                        if product_costs:
                            return product_costs[max(product_costs.keys())]
                        return 0
                df_sales['unit_cost'] = df_sales.apply(get_historical_cost, axis=1)
            elif 'unit_cost' not in df_sales.columns:
                df_sales['unit_cost'] = 0

            df_sales['total_cost'] = df_sales['unit_cost'] * df_sales['quantity']
            df_sales['gross_profit'] = df_sales['sales_amount'] - df_sales['total_cost']

            if stock_col:
                df_inv[stock_col] = clean_numeric_series(df_inv[stock_col])
                stock_map = df_inv.set_index('inv_product_id')[stock_col].to_dict()
                df_sales['current_stock'] = df_sales['product_id'].map(stock_map).fillna(0)
            else:
                df_sales['current_stock'] = 0
        else:
            df_sales['unit_cost'] = 0
            df_sales['total_cost'] = 0
            df_sales['gross_profit'] = 0
            df_sales['current_stock'] = 0
            df_sales['min_order_qty'] = 0

        # === שמירה בזיכרון ===
        st.session_state['df_transactions'] = df_sales.copy()

        # הודעת סיכום
        final_count = len(df_sales)
        total_qty = df_sales['quantity'].sum() if 'quantity' in df_sales.columns else 0
        st.success(f"✅ נטענו {final_count:,} עסקאות | סה\"כ כמות: {total_qty:,.0f}")

        # --- שלב 3: יצירת טבלת מוצרים מסוכמת ---
        agg_rules = {
            'product_name': 'first',
            'sales_amount': 'sum',
            'quantity': 'sum',
            'gross_profit': 'sum',
            'current_stock': 'max',
            'min_order_qty': 'max'
        }
        if 'category' in df_sales.columns:
            agg_rules['category'] = 'first'

        df_products = df_sales.groupby('product_id').agg(agg_rules).reset_index()

        df_products.rename(columns={
            'sales_amount': 'total_sales_value',
            'quantity': 'total_sales',
            'gross_profit': 'total_profit',
            'current_stock': 'stock_balance',
            'min_order_qty': 'reorder_point'
        }, inplace=True)

        # מחיר קנייה
        if df_inventory is not None and cost_lookup:
            def get_latest_cost(pid):
                pid = str(pid)
                product_costs = {y: c for (p, y), c in cost_lookup.items() if p == pid}
                if product_costs:
                    return product_costs[max(product_costs.keys())]
                return 0
            df_products['purchase_price'] = df_products['product_id'].apply(get_latest_cost)
        else:
            df_products['purchase_price'] = 0

        if 'reorder_point' not in df_products.columns:
            df_products['reorder_point'] = 0

        df_products['stock_status'] = 'לא ידוע'
        if 'stock_balance' in df_products.columns:
            df_products.loc[df_products['stock_balance'] == 0, 'stock_status'] = 'אזל מהמלאי'
            df_products.loc[df_products['stock_balance'] > 0, 'stock_status'] = 'תקין'

        # סיווג מהירות
        if not df_products.empty and 'total_sales' in df_products.columns:
            p80 = df_products['total_sales'].quantile(0.8)
            p50 = df_products['total_sales'].quantile(0.5)
            df_products['product_velocity'] = 'Slow'
            df_products.loc[df_products['total_sales'] >= p50, 'product_velocity'] = 'Medium'
            df_products.loc[df_products['total_sales'] >= p80, 'product_velocity'] = 'Fast'
            df_products.loc[df_products['total_sales'] == 0, 'product_velocity'] = 'Dead'

        return df_products

    except Exception as e:
        st.error(f"שגיאה בעיבוד הנתונים: {e}")
        import traceback
        st.code(traceback.format_exc())
        return None
