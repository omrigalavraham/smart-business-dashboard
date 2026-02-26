# ai_mapper.py

import streamlit as st
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser
import json
import os
from difflib import SequenceMatcher


def safe_str(value):
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    try:
        return str(value)
    except Exception:
        return ""


def fuzzy_match_column(required_col: str, uploaded_columns: list, threshold=0.6):
    best_match = None
    best_score = 0
    required_col_str = safe_str(required_col)
    required_col_lower = required_col_str.lower().strip()

    for col in uploaded_columns:
        col_str = safe_str(col)
        if col_str == required_col_str:
            return col

    for col in uploaded_columns:
        col_str = safe_str(col)
        if col_str.lower().strip() == required_col_lower:
            return col

    # מילון התאמות מעודכן לנתונים טרנזקציוניים
    semantic_keywords = {
        'product_id': ['product_id', 'מס. פריט', 'מזהה פריט', 'קוד פריט', 'item_code', 'sku'],
        'product_name': ['product_name', 'שם פריט', 'תיאור פריט', 'item_name', 'description'],
        'transaction_date': ['date', 'תאריך', 'תאריך ערך', 'תאריך מסמך', 'invoice_date'],
        'quantity': ['qty', 'quantity', 'כמות', 'יחידות', 'units'],
        'sales_amount': ['amount', 'total', 'ערך בש"ח', 'סה"כ', 'revenue', 'price', 'מחיר'],
        'customer_name': ['customer', 'name', 'שם לקוח', 'שם הלקוח', 'client'],
        'customer_id': ['customer_id', 'לקוח', 'קוד לקוח', 'מזהה לקוח'],
        'agent': ['agent', 'סוכן', 'איש מכירות', 'sales_rep'],
        'document_ref': ['ref', 'אסמכתא', 'חשבונית', 'invoice_num'],
        'details': ['details', 'פרטים', 'הערות']
    }

    if required_col_str in semantic_keywords:
        for keyword in semantic_keywords[required_col_str]:
            keyword_lower = safe_str(keyword).lower().strip()
            for col in uploaded_columns:
                col_str = safe_str(col)
                col_lower = col_str.lower().strip()
                if keyword_lower in col_lower or col_lower in keyword_lower:
                    score = SequenceMatcher(None, keyword_lower, col_lower).ratio()
                    if score > best_score:
                        best_score = score
                        best_match = col

    for col in uploaded_columns:
        col_str = safe_str(col)
        col_lower = col_str.lower().strip()
        score = SequenceMatcher(None, required_col_lower, col_lower).ratio()
        if score > best_score:
            best_score = score
            best_match = col

    if best_score >= threshold:
        return best_match
    return None


def get_fallback_mapping(required_columns: dict, uploaded_columns: list):
    fallback_mapping = {}
    for req_col in required_columns.keys():
        match = fuzzy_match_column(req_col, uploaded_columns, threshold=0.5)
        if match:
            fallback_mapping[req_col] = match
    return fallback_mapping


def get_ai_column_mapping(required_columns: dict, uploaded_columns: list, context="sales"):
    uploaded_columns_str = [safe_str(col) for col in uploaded_columns if safe_str(col)]
    api_key = os.getenv("OPENAI_API_KEY")

    if not api_key:
        return get_fallback_mapping(required_columns, uploaded_columns_str)

    try:
        llm = ChatOpenAI(model="gpt-4o", temperature=0)

        class JsonRepairingParser(JsonOutputParser):
            def parse(self, text: str):
                text = text.strip().replace("'", '"')
                try:
                    return json.loads(text)
                except json.JSONDecodeError:
                    start = text.find('{')
                    end = text.rfind('}') + 1
                    if start != -1 and end != -1:
                        try:
                            return json.loads(text[start:end])
                        except:
                            pass
                    try:
                        return super().parse(text)
                    except:
                        return {}

        parser = JsonRepairingParser()
        required_cols_with_desc = [f"{col} ({desc})" for col, desc in required_columns.items()]

        # התאמת הפרומפט לפי ההקשר
        context_description = "TRANSACTIONAL sales file (one row per sale)" if context == "sales" else "INVENTORY / PRODUCT LIST file (one row per product)"
        
        guidelines = """
            Guidelines:
            1. 'transaction_date' maps to columns like 'תאריך', 'Date'.
            2. 'sales_amount' maps to columns like 'ערך בש"ח', 'Total'.
            3. 'customer_name' maps to 'שם לקוח', 'Customer'.
        """
        
        if context == "inventory":
            guidelines = """
            Guidelines:
            1. 'product_id' maps to 'SKU', 'Item Code', 'מק"ט', 'קוד פריט'.
            2. 'stock_balance' maps to 'Quantity', 'Balance', 'יתרה', 'מלאי'.
            3. 'purchase_price' maps to 'Cost', 'Buy Price', 'מחיר קנייה', 'עלות'.
            """

        prompt = ChatPromptTemplate.from_template(
            f"""
            You are an expert data analyst mapping columns for a business dashboard.
            The user uploaded a {{context_description}}.
            Map the user's columns to the required schema.

            Required columns:
            {{required_cols_desc}}

            User's file columns:
            {{user_cols}}

            {guidelines}

            Return ONLY a valid JSON object:
            {{{{
              "product_id": "exact_column_name",
              ...
            }}}}
            """
        )

        chain = prompt | llm | parser
        response = chain.invoke({
            "context_description": context_description,
            "required_cols": list(required_columns.keys()),
            "required_cols_desc": required_cols_with_desc,
            "user_cols": uploaded_columns_str
        })

        if not isinstance(response, dict):
            return get_fallback_mapping(required_columns, uploaded_columns_str)

        final_mapping = {}
        for k, v in response.items():
            if k in required_columns and v and safe_str(v) in uploaded_columns_str:
                # Find original object
                for orig in uploaded_columns:
                    if safe_str(orig) == safe_str(v):
                        final_mapping[k] = orig
                        break

        # Complete missing with fallback
        unmapped = set(required_columns.keys()) - set(final_mapping.keys())
        if unmapped:
            fallback = get_fallback_mapping({k: required_columns[k] for k in unmapped}, uploaded_columns_str)
            # Find original objects for fallback
            for k, v in fallback.items():
                for orig in uploaded_columns:
                    if safe_str(orig) == safe_str(v):
                        final_mapping[k] = orig
                        break

        return final_mapping

    except Exception as e:
        return get_fallback_mapping(required_columns, uploaded_columns_str)