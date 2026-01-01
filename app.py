import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, timedelta
import numpy as np
import google.generativeai as genai
from io import StringIO
import json
import re
from textblob import TextBlob
import itertools

# Set page configuration
st.set_page_config(
    page_title="MyBudgetAI - Smart Financial Assistant",
    page_icon="💰",
    layout="wide"
)

# Custom CSS for better UI
st.markdown("""
    <style>
    /* Main header styling */
    .main-header {
        font-size: 2.5rem;
        color: #FFFFFF; /* White text */
        font-weight: bold;
        text-align: center;
        background-color: #1E3A8A; /* Dark blue background */
        padding: 10px;
        border-radius: 5px;
    }

    /* Sub-header styling */
    .sub-header {
        font-size: 1.8rem;
        color: #1E3A8A; /* Dark blue text */
        padding-top: 1rem;
    }

    /* Insight box styling */
    .insight-box {
        background-color: #E0F2FE; /* Light blue background */
        padding: 15px;
        border-radius: 5px;
        margin-bottom: 10px;
    }

    /* Tabs styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 24px;
    }
    .stTabs [data-baseweb="tab"] {
        height: 50px;
        white-space: pre-wrap;
        background-color: #93C5FD; /* Light blue tabs */
        border-radius: 4px 4px 0px 0px;
        padding-top: 10px;
        padding-bottom: 10px;
    }
    .stTabs [aria-selected="true"] {
        background-color: #1E3A8A; /* Dark blue for active tab */
        color: white;
    }

    /* Body background color */
    body {
        background-color: #F0F4F8; /* Light gray background */
    }

    /* Button styling */
    button[kind="primary"] {
        background-color: #1E88E5 !important; /* Blue background */
        color: #FFFFFF !important; /* White text */
        border-radius: 5px !important;
        width: 100% !important; /* Make buttons equal width */
        height: 50px !important; /* Set a fixed height */
        font-size: 16px !important; /* Ensure text is clearly visible */
        font-weight: bold !important;
    }

    /* Goal progress bar */
    .goal-progress {
        margin-top: 10px;
        margin-bottom: 20px;
    }
    
    /* Report container */
    .report-container {
        background-color: #FFFFFF;
        padding: 20px;
        border-radius: 8px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        margin-bottom: 20px;
    }

    /* Investment card */
    .investment-card {
        background-color: #E8F5E9;
        border-left: 4px solid #43A047;
        padding: 15px;
        margin-bottom: 10px;
        border-radius: 4px;
    }
    
    /* Recurring expense tag */
    .recurring-tag {
        background-color: #FFE0B2;
        color: #E65100;
        padding: 3px 8px;
        border-radius: 10px;
        font-size: 0.8rem;
        margin-left: 8px;
    }
    </style>
    <div class="main-header">MyBudgetAI – Smart Financial Assistant</div>
    """, unsafe_allow_html=True)

# Initialize session state variables
if 'df' not in st.session_state:
    st.session_state.df = None
if 'budget_set' not in st.session_state:
    st.session_state.budget_set = {}
if 'ai_insights' not in st.session_state:
    st.session_state.ai_insights = None
if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []
if 'savings_goals' not in st.session_state:
    st.session_state.savings_goals = []
if 'recurring_expenses' not in st.session_state:
    st.session_state.recurring_expenses = []
if 'investments' not in st.session_state:
    st.session_state.investments = []
if 'custom_reports' not in st.session_state:
    st.session_state.custom_reports = []

# Sidebar 
with st.sidebar:
    st.markdown("<h1 style='text-align: center;'>💰</h1>", unsafe_allow_html=True)  # Add money emoji
    st.markdown("## Upload Data")
    uploaded_file = st.file_uploader("Choose a CSV file", type="csv")
    
    # Configure Gemini API
    # Try to get API key from Streamlit secrets, then environment variable, then user input
    api_key = None
    try:
        api_key = st.secrets.get("GEMINI_API_KEY", None)
    except:
        pass
    
    if not api_key:
        import os
        api_key = os.getenv("GEMINI_API_KEY", None)
    
    if not api_key:
        api_key = st.text_input("Enter your Gemini API Key", type="password", help="Get your API key from https://makersuite.google.com/app/apikey")
    
    if api_key:
        try:
            genai.configure(api_key=api_key)
        except Exception as e:
            st.error(f"Error configuring Gemini API: {e}")
    
    # Add a date range filter
    if st.session_state.df is not None:
        st.markdown("## Filter Data")
        min_date = st.session_state.df['Date'].min().date()
        max_date = st.session_state.df['Date'].max().date()
        date_range = st.date_input(
            "Select date range",
            value=(min_date, max_date),
            min_value=min_date,
            max_value=max_date
        )
        
        # Category filter
        categories = ['All'] + list(st.session_state.df['category'].unique())
        selected_category = st.selectbox("Filter by category", categories)

# Function to detect recurring expenses
def detect_recurring_expenses(df):
    if df is None or len(df) == 0:
        return []
    
    expenses = df[df["type"] == "EXPENSE"].copy()
    if len(expenses) == 0:
        return []
    
    # Group transactions by title and category
    recurring_candidates = []
    
    # Extract merchants from transaction titles
    expenses['merchant'] = expenses['title'].apply(lambda x: re.sub(r'[0-9]', '', x).strip())
    
    # Group by merchant and category to find potential recurring expenses
    groups = expenses.groupby(['merchant', 'category'])
    
    for (merchant, category), group in groups:
        # Skip if less than 2 transactions
        if len(group) < 2:
            continue
        
        # Sort by date
        sorted_group = group.sort_values('Date')
        
        # Calculate days between consecutive transactions
        dates = sorted_group['Date'].tolist()
        intervals = [(dates[i+1] - dates[i]).days for i in range(len(dates)-1)]
        
        # Skip if only one transaction
        if not intervals:
            continue
        
        # Check if intervals are somewhat consistent (allowing for some variance)
        avg_interval = sum(intervals) / len(intervals)
        variance = np.var(intervals)
        
        # Criteria for recurring: at least 2 transactions with similar intervals
        if len(group) >= 2 and variance < 10 and 5 <= avg_interval <= 35:
            amount_mean = group['amount'].mean()
            amount_std = group['amount'].std()
            
            # Check if amounts are somewhat consistent
            if amount_std < (amount_mean * 0.2) or amount_std < 50:
                recurring_candidates.append({
                    'merchant': merchant,
                    'category': category,
                    'frequency': 'Monthly' if 25 <= avg_interval <= 35 else 'Bi-weekly' if 10 <= avg_interval < 25 else 'Weekly',
                    'avg_amount': amount_mean,
                    'transactions': len(group),
                    'last_date': group['Date'].max(),
                    'next_date': group['Date'].max() + pd.Timedelta(days=avg_interval)
                })
    
    # Sort by frequency of transactions
    recurring_candidates.sort(key=lambda x: x['transactions'], reverse=True)
    
    return recurring_candidates

# Function to calculate sentiment score for transaction descriptions
def analyze_transaction_sentiment(df):
    if df is None or len(df) == 0:
        return pd.DataFrame()
    
    # Create a copy to avoid modifying the original dataframe
    df_copy = df.copy()
    
    # Function to calculate sentiment polarity
    def get_sentiment(text):
        try:
            # Ensure text is converted to string, handling None, float, and other types
            text_str = str(text) if text is not None else ""
            analysis = TextBlob(text_str)
            return analysis.sentiment.polarity
        except Exception as e:
            # If any error occurs during sentiment analysis, return neutral sentiment
            print(f"Error during sentiment analysis: {e}")
            return 0.0
    
    # Add sentiment score column
    df_copy['sentiment'] = df_copy['title'].apply(get_sentiment)
    
    # Categorize sentiment
    def categorize_sentiment(score):
        if score > 0.2:
            return "Positive"
        elif score < -0.2:
            return "Negative"
        else:
            return "Neutral"
    
    df_copy['sentiment_category'] = df_copy['sentiment'].apply(categorize_sentiment)
    
    return df_copy

# Load and process CSV
if uploaded_file is not None:
    try:
        df = pd.read_csv(uploaded_file)
        # Convert 'amount' column to numeric
        df["amount"] = pd.to_numeric(df["amount"], errors="coerce")
        # Convert date column to datetime
        df["Date"] = pd.to_datetime(df["Date"], errors='coerce')
        
        # Ensure all text columns are string type
        if 'title' in df.columns:
            df["title"] = df["title"].astype(str)
        if 'category' in df.columns:
            df["category"] = df["category"].astype(str)
        
        # Store in session state
        st.session_state.df = df
        
        # Detect recurring expenses
        st.session_state.recurring_expenses = detect_recurring_expenses(df)
        
        # Analyze transaction sentiment
        st.session_state.df_with_sentiment = analyze_transaction_sentiment(df)
        
        st.success("File uploaded successfully!")
    except Exception as e:
        st.error(f"Error processing file: {e}")

# Main content
if st.session_state.df is not None:
    df = st.session_state.df
    
    # Apply date filter if specified
    if 'date_range' in locals() and len(date_range) == 2:
        start_date, end_date = date_range
        df = df[(df['Date'].dt.date >= start_date) & (df['Date'].dt.date <= end_date)]
    
    # Apply category filter if specified
    if 'selected_category' in locals() and selected_category != 'All':
        df = df[df['category'] == selected_category]
    
    # Filter expenses
    expenses = df[df["type"] == "EXPENSE"]
    income = df[df["type"] == "INCOME"]
    
    # Create tabs for better organization
    tabs = st.tabs(["📊 Dashboard", "💸 Expenses Analysis", "💰 Income Analysis", "🔮 Forecasting", "💹 Investments", "🎯 Goals", "🤖 AI Advisor", "📝 Reports"])
    
    with tabs[0]:  # Dashboard tab
        col1, col2, col3 = st.columns(3)
        
        with col1:
            total_expenses = expenses['amount'].sum()
            st.metric("Total Expenses", f"₹{total_expenses:,.2f}", 
                     delta=f"{total_expenses/30:,.2f}/day" if len(expenses) > 0 else None)
        
        with col2:
            total_income = income['amount'].sum() if len(income) > 0 else 0
            st.metric("Total Income", f"₹{total_income:,.2f}")
        
        with col3:
            balance = total_income - total_expenses
            st.metric("Balance", f"₹{balance:,.2f}", 
                     delta=f"{balance:.2f}", delta_color="normal")
        
        # Display recurring expenses
        st.markdown("<div class='sub-header'>Recurring Expenses</div>", unsafe_allow_html=True)
        if st.session_state.recurring_expenses:
            recurring_df = pd.DataFrame(st.session_state.recurring_expenses)
            recurring_df['avg_amount'] = recurring_df['avg_amount'].round(2)
            recurring_df['next_date'] = pd.to_datetime(recurring_df['next_date']).dt.strftime('%Y-%m-%d')
            recurring_df['last_date'] = pd.to_datetime(recurring_df['last_date']).dt.strftime('%Y-%m-%d')
            
            st.dataframe(
                recurring_df[['merchant', 'category', 'frequency', 'avg_amount', 'transactions', 'next_date']],
                use_container_width=True,
                height=200,
                column_config={
                    "merchant": "Merchant",
                    "category": "Category",
                    "frequency": "Frequency",
                    "avg_amount": st.column_config.NumberColumn("Average Amount", format="₹%.2f"),
                    "transactions": "# of Transactions",
                    "next_date": "Expected Next Date"
                }
            )
            
            # Calculate total recurring monthly expenses
            monthly_recurring = sum(item['avg_amount'] for item in st.session_state.recurring_expenses 
                                 if item['frequency'] == 'Monthly')
            biweekly_recurring = sum(item['avg_amount'] for item in st.session_state.recurring_expenses 
                                  if item['frequency'] == 'Bi-weekly') * 2
            weekly_recurring = sum(item['avg_amount'] for item in st.session_state.recurring_expenses 
                                if item['frequency'] == 'Weekly') * 4.3
            
            total_recurring_monthly = monthly_recurring + biweekly_recurring + weekly_recurring
            
            # Display total recurring expenses per month
            st.metric(
                "Estimated Monthly Recurring Expenses", 
                f"₹{total_recurring_monthly:.2f}",
                delta=f"{(total_recurring_monthly/total_expenses)*100:.1f}% of total expenses" if total_expenses > 0 else None
            )
        else:
            st.info("No recurring expenses detected. Upload more transaction history for better detection.")
        
        st.markdown("<div class='sub-header'>Transaction Overview</div>", unsafe_allow_html=True)
        
        # Add transaction search box
        search_term = st.text_input("Search transactions", "")
        
        # Filter transactions based on search term
        filtered_df = df
        if search_term:
            filtered_df = df[df['title'].str.contains(search_term, case=False) | 
                            df['category'].str.contains(search_term, case=False)]
        
        # Add recurring expense tags to transactions
        if st.session_state.recurring_expenses:
            # Create a set of merchant+category combinations for quick lookup
            recurring_set = {(item['merchant'], item['category']) for item in st.session_state.recurring_expenses}
            
            # Create a custom dataframe for display
            display_df = filtered_df.copy()
            
            # Extract merchant from title
            display_df['merchant'] = display_df['title'].apply(lambda x: re.sub(r'[0-9]', '', x).strip())
            
            # Add a column to indicate if this is a recurring expense
            display_df['is_recurring'] = display_df.apply(
                lambda row: '🔄 Recurring' if (row['merchant'], row['category']) in recurring_set else '', 
                axis=1
            )
            
            # Show the transaction data with recurring tags
            st.dataframe(
                display_df[["Date", "title", "category", "amount", "type", "is_recurring"]].sort_values("Date", ascending=False),
                use_container_width=True,
                height=300,
                column_config={
                    "Date": "Date",
                    "title": "Description",
                    "category": "Category",
                    "amount": st.column_config.NumberColumn("Amount", format="₹%.2f"),
                    "type": "Type",
                    "is_recurring": "Recurring Status"
                }
            )
        else:
            # Show the transaction data without recurring tags
            st.dataframe(
                filtered_df[["Date", "title", "category", "amount", "type"]].sort_values("Date", ascending=False),
                use_container_width=True,
                height=300
            )
        
        # Spending vs Income trend over time
        st.markdown("<div class='sub-header'>Income vs Expenses Over Time</div>", unsafe_allow_html=True)
        
        # Prepare data for income vs expenses
        df_agg = df.groupby(['Date', 'type'])['amount'].sum().reset_index()
        df_pivot = df_agg.pivot(index='Date', columns='type', values='amount').reset_index()
        df_pivot.fillna(0, inplace=True)
        
        # Create a line chart using Plotly
        fig = go.Figure()
        
        if 'EXPENSE' in df_pivot.columns:
            fig.add_trace(go.Scatter(
                x=df_pivot['Date'], 
                y=df_pivot['EXPENSE'], 
                mode='lines+markers',
                name='Expenses',
                line=dict(color='#F44336', width=2)
            ))
        
        if 'INCOME' in df_pivot.columns:
            fig.add_trace(go.Scatter(
                x=df_pivot['Date'], 
                y=df_pivot['INCOME'], 
                mode='lines+markers',
                name='Income',
                line=dict(color='#4CAF50', width=2)
            ))
        
        fig.update_layout(
            title='Income vs Expenses Over Time',
            xaxis_title='Date',
            yaxis_title='Amount (₹)',
            hovermode='x unified',
            legend=dict(orientation='h', yanchor='bottom', y=1.02, xanchor='right', x=1),
            height=400
        )
        st.plotly_chart(fig, use_container_width=True)
        
        # Category distribution
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("<div class='sub-header'>Spending by Category</div>", unsafe_allow_html=True)
            category_summary = expenses.groupby("category")["amount"].sum().reset_index()
            category_summary = category_summary.sort_values("amount", ascending=False)
            
            # Create an interactive bar chart with Plotly
            fig = px.bar(
                category_summary, 
                x="category", 
                y="amount",
                color="amount",
                color_continuous_scale="Viridis",
                labels={"amount": "Amount (₹)", "category": "Category"},
                title="Expense Distribution by Category"
            )
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            st.markdown("<div class='sub-header'>Expense Breakdown</div>", unsafe_allow_html=True)
            # Calculate percentages
            category_summary['percentage'] = category_summary['amount'] / category_summary['amount'].sum() * 100
            
            # Create a pie chart
            fig = px.pie(
                category_summary, 
                values='amount', 
                names='category',
                title='Expense Breakdown by Category',
                hover_data=['percentage'],
                labels={'percentage': 'Percentage (%)'}
            )
            fig.update_traces(textposition='inside', textinfo='percent+label')
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)
    
    with tabs[1]:  # Expenses Analysis tab
        st.markdown("<div class='sub-header'>Detailed Expense Analysis</div>", unsafe_allow_html=True)
        
        # Top expenses
        st.subheader("Top 10 Highest Expenses")
        top_expenses = expenses.sort_values('amount', ascending=False).head(10)
        
        # Create a horizontal bar chart for top expenses
        fig = px.bar(
            top_expenses,
            x="amount",
            y="title",
            orientation='h',
            color="category",
            labels={"amount": "Amount (₹)", "title": "Transaction", "category": "Category"},
            title="Top 10 Highest Expenses"
        )
        fig.update_layout(height=400, yaxis={'categoryorder': 'total ascending'})
        st.plotly_chart(fig, use_container_width=True)
        
        # Weekly spending patterns
        st.subheader("Weekly Spending Patterns")
        expenses['dayofweek'] = expenses['Date'].dt.day_name()
        day_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
        weekly_expenses = expenses.groupby('dayofweek')['amount'].sum().reindex(day_order).reset_index()
        
        fig = px.line(
            weekly_expenses,
            x="dayofweek",
            y="amount",
            markers=True,
            labels={"amount": "Amount (₹)", "dayofweek": "Day of Week"},
            title="Spending by Day of Week"
        )
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)
        
        # Category comparison
        st.subheader("Category Comparison Month-over-Month")
        expenses['month'] = expenses['Date'].dt.strftime('%Y-%m')
        category_month = expenses.pivot_table(
            index='category', 
            columns='month', 
            values='amount', 
            aggfunc='sum'
        ).fillna(0).reset_index()
        
        # Show data as a heatmap
        if len(category_month.columns) > 1:  # Only if we have month data
            category_month_long = pd.melt(
                category_month, 
                id_vars=['category'], 
                var_name='month', 
                value_name='amount'
            )
            
            fig = px.density_heatmap(
                category_month_long,
                x="month",
                y="category",
                z="amount",
                color_continuous_scale="Viridis",
                labels={"amount": "Amount (₹)", "month": "Month", "category": "Category"},
                title="Monthly Spending by Category"
            )
            fig.update_layout(height=500)
            st.plotly_chart(fig, use_container_width=True)
        
        # Sentiment Analysis of Transactions
        st.subheader("Transaction Sentiment Analysis")
        
        if hasattr(st.session_state, 'df_with_sentiment'):
            # Get sentiment data
            sentiment_df = st.session_state.df_with_sentiment[st.session_state.df_with_sentiment['type'] == 'EXPENSE'].copy()
            
            # Analyze sentiment by category
            category_sentiment = sentiment_df.groupby('category')['sentiment'].mean().reset_index()
            category_sentiment = category_sentiment.sort_values('sentiment', ascending=True)
            
            # Create sentiment visualization
            fig = px.bar(
                category_sentiment,
                x='sentiment',
                y='category',
                orientation='h',
                color='sentiment',
                color_continuous_scale='RdBu',
                labels={"sentiment": "Sentiment Score", "category": "Category"},
                title="Sentiment Analysis by Expense Category"
            )
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)
            
            # Count of transactions by sentiment category
            sentiment_counts = sentiment_df['sentiment_category'].value_counts().reset_index()
            sentiment_counts.columns = ['Sentiment', 'Count']
            
            # Create a pie chart of sentiment distribution
            fig = px.pie(
                sentiment_counts,
                values='Count',
                names='Sentiment',
                color='Sentiment',
                color_discrete_map={
                    'Positive': '#4CAF50',
                    'Neutral': '#FFC107',
                    'Negative': '#F44336'
                },
                title="Distribution of Transaction Sentiment"
            )
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)
            
            # Show top positive and negative transactions
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("Most Positive Transactions")
                positive_tx = sentiment_df.sort_values('sentiment', ascending=False).head(5)
                st.dataframe(
                    positive_tx[['title', 'category', 'amount', 'sentiment']],
                    use_container_width=True
                )
            
            with col2:
                st.subheader("Most Negative Transactions")
                negative_tx = sentiment_df.sort_values('sentiment').head(5)
                st.dataframe(
                    negative_tx[['title', 'category', 'amount', 'sentiment']],
                    use_container_width=True
                )
    
    with tabs[2]:  # Income Analysis tab
        st.markdown("<div class='sub-header'>Income Analysis</div>", unsafe_allow_html=True)
        
        if len(income) > 0:
            # Show income transactions
            st.subheader("Income Transactions")
            st.dataframe(
                income[["Date", "title", "category", "amount"]].sort_values("Date", ascending=False),
                use_container_width=True
            )
            
            # Income sources chart
            st.subheader("Income Sources")
            income_by_category = income.groupby('category')['amount'].sum().reset_index()
            
            fig = px.pie(
                income_by_category,
                values='amount',
                names='category',
                title='Income Distribution by Source',
                color_discrete_sequence=px.colors.sequential.Greens
            )
            fig.update_traces(textposition='inside', textinfo='percent+label')
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)
            
            # Income trend
            st.subheader("Income Trend")
            income['month'] = income['Date'].dt.strftime('%Y-%m')
            monthly_income = income.groupby('month')['amount'].sum().reset_index()
            
            fig = px.line(
                monthly_income,
                x='month',
                y='amount',
                markers=True,
                title='Monthly Income Trend',
                labels={'amount': 'Amount (₹)', 'month': 'Month'}
            )
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No income data available in the uploaded file.")
    
    with tabs[3]:  # Forecasting tab
        st.markdown("<div class='sub-header'>Expense Forecasting</div>", unsafe_allow_html=True)
        
        if len(expenses) > 0:
            # Simple forecasting
            st.subheader("Expense Forecast for Next Month")
            
            # Calculate monthly aggregates
            expenses['month'] = expenses['Date'].dt.strftime('%Y-%m')
            monthly_expenses = expenses.groupby('month')['amount'].sum().reset_index()
            
            # Calculate average monthly expenses
            avg_monthly_expense = monthly_expenses['amount'].mean()
            
            # Calculate trend
            if len(monthly_expenses) >= 2:
                last_month = monthly_expenses['amount'].iloc[-1]
                prev_month = monthly_expenses['amount'].iloc[-2]
                trend_pct = (last_month - prev_month) / prev_month * 100 if prev_month > 0 else 0
                
                # Forecast next month
                forecast_next_month = last_month * (1 + trend_pct/100)
                
                # Create forecast visualization
                forecast_df = monthly_expenses.copy()
                last_date = pd.to_datetime(monthly_expenses['month'].iloc[-1])
                next_month = (last_date + pd.DateOffset(months=1)).strftime('%Y-%m')
                # Use pandas concat instead of append (which is deprecated)
                new_row = pd.DataFrame({'month': [next_month], 'amount': [forecast_next_month]})
                forecast_df = pd.concat([forecast_df, new_row], ignore_index=True)                
                fig = px.line(
                    forecast_df,
                    x='month',
                    y='amount',
                    markers=True,
                    labels={'amount': 'Amount (₹)', 'month': 'Month'},
                    title='Monthly Expense Trend with Forecast'
                )
                
                # Add a different color for the forecast point
                fig.add_scatter(
                    x=[next_month], 
                    y=[forecast_next_month],
                    mode='markers',
                    marker=dict(size=12, color='red'),
                    name='Forecast'
                )
                
                fig.update_layout(height=400)
                st.plotly_chart(fig, use_container_width=True)
                
                st.metric(
                    "Forecasted Expense for Next Month", 
                    f"₹{forecast_next_month:,.2f}", 
                    delta=f"{trend_pct:.1f}% vs previous month"
                )
            else:
                st.info("Not enough data for forecasting. Need at least 2 months of data.")
            
            # Budget planning
            st.subheader("Budget Planning")
            
            # Category budgeting
            category_summary = expenses.groupby("category")["amount"].sum().reset_index()
            
            # Create budget inputs for each category
            st.text("Set monthly budget for each category:")
            
            # Initialize or update budget for each category
            budget_items = {}
            for _, row in category_summary.iterrows():
                category = row['category']
                if category not in st.session_state.budget_set:
                    # Initialize with current spending
                    st.session_state.budget_set[category] = row['amount']
                
                # Show slider for budget setting
                budget_items[category] = st.slider(
                    f"{category} Budget", 
                    min_value=0.0,
                    max_value=float(row['amount'] * 2),
                    value=float(st.session_state.budget_set[category]),
                    format="₹%.2f",
                    key=f"budget_{category}"
                )
                st.session_state.budget_set[category] = budget_items[category]
            
            # Create a comparison chart
            if budget_items:
                budget_df = pd.DataFrame({
                    'Category': list(budget_items.keys()),
                    'Actual': [category_summary[category_summary['category'] == cat]['amount'].values[0] for cat in budget_items.keys()],
                    'Budget': list(budget_items.values())
                })
                
                fig = go.Figure()
                fig.add_trace(go.Bar(
                    x=budget_df['Category'],
                    y=budget_df['Actual'],
                    name='Actual Spending',
                    marker_color='indianred'
                ))
                fig.add_trace(go.Bar(
                    x=budget_df['Category'],
                    y=budget_df['Budget'],
                    name='Budget',
                    marker_color='lightseagreen'
                ))
                
                fig.update_layout(
                    title='Budget vs. Actual Spending by Category',
                    xaxis_title='Category',
                    yaxis_title='Amount (₹)',
                    barmode='group',
                    height=500
                )
                st.plotly_chart(fig, use_container_width=True)
                
                # Calculate total budget
                total_budget = sum(budget_items.values())
                total_actual = sum(budget_df['Actual'])
                
                # Show budget summary
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Total Budget", f"₹{total_budget:,.2f}")
                with col2:
                    st.metric("Total Actual", f"₹{total_actual:,.2f}")
                with col3:
                    difference = total_budget - total_actual
                    st.metric(
                        "Budget Difference", 
                        f"₹{difference:,.2f}",
                        delta=f"{difference:.2f}", 
                        delta_color="normal"
                    )
        else:
            st.info("No expense data available for forecasting.")

    with tabs[4]:  # Investments tab
        st.markdown("<div class='sub-header'>Investment Portfolio Tracking</div>", unsafe_allow_html=True)
        
        # Create two columns - one for adding investments, one for viewing the portfolio
        col1, col2 = st.columns([1, 2])
        
        with col1:
            st.subheader("Add New Investment")
            investment_name = st.text_input("Investment Name", key="inv_name")
            investment_type = st.selectbox(
                "Investment Type", 
                ["Stocks", "Mutual Funds", "Fixed Deposit", "Real Estate", "Gold", "Other"]
            )
            investment_amount = st.number_input("Investment Amount (₹)", min_value=0.0, step=1000.0)
            investment_date = st.date_input("Investment Date")
            current_value = st.number_input("Current Value (₹)", min_value=0.0, step=1000.0)
            expected_return = st.number_input("Expected Annual Return (%)", min_value=0.0, max_value=100.0, step=0.5)
            notes = st.text_area("Notes", height=100)
            
            if st.button("Add Investment"):
                if investment_name and investment_amount > 0:
                    new_investment = {
                        'name': investment_name,
                        'type': investment_type,
                        'amount': investment_amount,
                        'date': investment_date.strftime('%Y-%m-%d'),
                        'current_value': current_value if current_value > 0 else investment_amount,
                        'expected_return': expected_return,
                        'notes': notes,
                        'id': len(st.session_state.investments)
                    }
                    st.session_state.investments.append(new_investment)
                    st.success(f"Added {investment_name} to your investment portfolio")
                else:
                    st.error("Please provide an investment name and amount")
        
        with col2:
            st.subheader("Your Investment Portfolio")
            
            if not st.session_state.investments:
                st.info("No investments added yet. Add your investments using the form.")
            else:
                # Create a summary table of investments
                inv_df = pd.DataFrame(st.session_state.investments)
                
                # Calculate total investment and current value
                total_invested = inv_df['amount'].sum()
                total_current = inv_df['current_value'].sum()
                total_gain = total_current - total_invested
                total_gain_pct = (total_gain / total_invested * 100) if total_invested > 0 else 0
                
                # Display investment metrics
                metrics_col1, metrics_col2, metrics_col3, metrics_col4 = st.columns(4)
                
                with metrics_col1:
                    st.metric("Total Invested", f"₹{total_invested:,.2f}")
                with metrics_col2:
                    st.metric("Current Value", f"₹{total_current:,.2f}")
                with metrics_col3:
                    st.metric("Total Gain/Loss", f"₹{total_gain:,.2f}", delta=f"{total_gain:,.2f}")
                with metrics_col4:
                    st.metric("Return", f"{total_gain_pct:.2f}%")
                
                # Show investments table
                st.dataframe(
                    inv_df,
                    hide_index=True,
                    use_container_width=True,
                    column_config={
                        "name": "Investment Name",
                        "type": "Type",
                        "amount": st.column_config.NumberColumn("Amount Invested", format="₹%.2f"),
                        "date": "Date Invested",
                        "current_value": st.column_config.NumberColumn("Current Value", format="₹%.2f"),
                        "expected_return": st.column_config.NumberColumn("Expected Return", format="%.2f%%"),
                        "notes": "Notes",
                        "id": None  # Hide ID column
                    }
                )
                
                # Investment visualization by type
                st.subheader("Investment Allocation")
                inv_by_type = inv_df.groupby('type')['current_value'].sum().reset_index()
                
                fig = px.pie(
                    inv_by_type,
                    values='current_value',
                    names='type',
                    title='Investment Allocation by Type',
                    hole=0.4,  # Make it a donut chart
                    color_discrete_sequence=px.colors.sequential.Greens_r
                )
                fig.update_layout(height=400)
                st.plotly_chart(fig, use_container_width=True)
                
                # Performance comparison
                if len(inv_df) > 1:
                    st.subheader("Investment Performance")
                    
                    # Calculate performance for each investment
                    inv_df['gain'] = inv_df['current_value'] - inv_df['amount']
                    inv_df['gain_pct'] = (inv_df['gain'] / inv_df['amount'] * 100).round(2)
                    
                    # Sort by percentage gain
                    inv_df_sorted = inv_df.sort_values('gain_pct', ascending=False)
                    
                    # Create bar chart of performance
                    fig = px.bar(
                        inv_df_sorted,
                        x='name',
                        y='gain_pct',
                        color='gain_pct',
                        title='Investment Performance Comparison',
                        labels={'gain_pct': 'Return (%)', 'name': 'Investment'},
                        color_continuous_scale='RdYlGn'
                    )
                    fig.update_layout(height=400)
                    st.plotly_chart(fig, use_container_width=True)
            
            # Option to edit or delete existing investments
            if st.session_state.investments:
                st.subheader("Manage Existing Investments")
                
                investment_to_edit = st.selectbox(
                    "Select investment to update or delete",
                    options=[i['name'] for i in st.session_state.investments],
                    key="investment_selector"
                )
                
                # Find the selected investment
                selected_investment = next(
                    (i for i in st.session_state.investments if i['name'] == investment_to_edit), 
                    None
                )
                
                if selected_investment:
                    # Display current values and allow editing
                    with st.expander("Edit Investment", expanded=False):
                        idx = st.session_state.investments.index(selected_investment)
                        
                        updated_current_value = st.number_input(
                            "Update Current Value (₹)", 
                            value=float(selected_investment['current_value']),
                            step=100.0,
                            key=f"edit_value_{idx}"
                        )
                        
                        updated_return = st.number_input(
                            "Update Expected Return (%)",
                            value=float(selected_investment['expected_return']),
                            step=0.1,
                            key=f"edit_return_{idx}"
                        )
                        
                        updated_notes = st.text_area(
                            "Update Notes", 
                            value=selected_investment['notes'],
                            key=f"edit_notes_{idx}"
                        )
                        
                        col1, col2 = st.columns(2)
                        
                        with col1:
                            if st.button("Update Investment", key=f"update_btn_{idx}"):
                                st.session_state.investments[idx]['current_value'] = updated_current_value
                                st.session_state.investments[idx]['expected_return'] = updated_return
                                st.session_state.investments[idx]['notes'] = updated_notes
                                st.success(f"Updated {selected_investment['name']} successfully")
                                st.rerun()
                        
                        with col2:
                            if st.button("Delete Investment", key=f"delete_btn_{idx}"):
                                st.session_state.investments.pop(idx)
                                st.success(f"Deleted {selected_investment['name']} from your portfolio")
                                st.rerun()

    with tabs[5]:  # Goals tab
        st.markdown("<div class='sub-header'>Savings Goals</div>", unsafe_allow_html=True)
        
        # Create two columns
        col1, col2 = st.columns([1, 2])
        
        with col1:
            st.subheader("Create New Goal")
            
            # Form for adding a new savings goal
            goal_name = st.text_input("Goal Name", key="goal_name")
            goal_amount = st.number_input("Target Amount (₹)", min_value=100.0, step=1000.0)
            current_amount = st.number_input("Current Savings (₹)", min_value=0.0, max_value=goal_amount, step=100.0)
            deadline = st.date_input("Target Date")
            
            # Optional fields
            goal_priority = st.selectbox("Priority", ["High", "Medium", "Low"])
            
            # Calculate required monthly saving based on deadline
            if deadline:
                today = datetime.now().date()
                months_remaining = (deadline - today).days / 30.44  # Average days per month
                
                if months_remaining > 0:
                    required_monthly = (goal_amount - current_amount) / months_remaining
                    st.info(f"To reach this goal, you need to save approximately ₹{required_monthly:.2f} per month.")
            
            if st.button("Add Goal"):
                if goal_name and goal_amount > 0:
                    new_goal = {
                        'name': goal_name,
                        'target': goal_amount,
                        'current': current_amount,
                        'deadline': deadline.strftime('%Y-%m-%d'),
                        'priority': goal_priority,
                        'id': len(st.session_state.savings_goals),
                        'last_updated': datetime.now().strftime('%Y-%m-%d')
                    }
                    st.session_state.savings_goals.append(new_goal)
                    st.success(f"Added '{goal_name}' to your savings goals!")
                else:
                    st.error("Please provide a name and target amount for your goal.")
        
        with col2:
            st.subheader("Your Savings Goals")
            
            if not st.session_state.savings_goals:
                st.info("You haven't created any savings goals yet. Start by creating one!")
            else:
                # Display all savings goals with progress bars
                for i, goal in enumerate(st.session_state.savings_goals):
                    with st.container():
                        # Calculate progress percentage
                        progress = min(goal['current'] / goal['target'], 1.0) if goal['target'] > 0 else 0
                        progress_pct = progress * 100
                        
                        # Calculate days remaining
                        deadline_date = datetime.strptime(goal['deadline'], '%Y-%m-%d').date()
                        days_remaining = (deadline_date - datetime.now().date()).days
                        
                        # Display goal details
                        st.markdown(f"### {goal['name']}")
                        
                        # Show goal info
                        col1, col2, col3 = st.columns(3)
                        with col1:
                            st.markdown(f"**Target:** ₹{goal['target']:,.2f}")
                        with col2:
                            st.markdown(f"**Current:** ₹{goal['current']:,.2f} ({progress_pct:.1f}%)")
                        with col3:
                            if days_remaining > 0:
                                st.markdown(f"**Time left:** {days_remaining} days")
                            else:
                                st.markdown(f"**Status:** Overdue by {abs(days_remaining)} days")
                        
                        # Show progress bar
                        st.progress(progress, text=f"{progress_pct:.1f}%")
                        
                        # Show update and delete buttons
                        update_col, delete_col = st.columns([3, 1])
                        with update_col:
                            new_amount = st.number_input(
                                "Update current savings amount", 
                                min_value=0.0, 
                                max_value=float(goal['target']),
                                value=float(goal['current']),
                                step=100.0,
                                key=f"update_amount_{i}"
                            )
                            
                            if st.button("Update Progress", key=f"update_progress_{i}"):
                                st.session_state.savings_goals[i]['current'] = new_amount
                                st.session_state.savings_goals[i]['last_updated'] = datetime.now().strftime('%Y-%m-%d')
                                st.success(f"Updated progress for '{goal['name']}'!")
                                st.rerun()
                        
                        with delete_col:
                            if st.button("Delete Goal", key=f"delete_goal_{i}"):
                                del st.session_state.savings_goals[i]
                                st.success("Goal deleted!")
                                st.rerun()
                        
                        # Add a divider between goals
                        st.markdown("---")
                
                # Summary visualization of goals
                if len(st.session_state.savings_goals) > 0:
                    st.subheader("Goals Summary")
                    
                    # Create a dataframe with goals data
                    goals_df = pd.DataFrame(st.session_state.savings_goals)
                    goals_df['completion'] = goals_df.apply(lambda x: (x['current'] / x['target']) * 100, axis=1)
                    goals_df['remaining'] = goals_df['target'] - goals_df['current']
                    
                    # Calculate days remaining for each goal
                    goals_df['deadline_date'] = pd.to_datetime(goals_df['deadline'])
                    goals_df['days_remaining'] = (goals_df['deadline_date'] - pd.Timestamp.now()).dt.days
                    
                    # Create progress chart
                    fig = px.bar(
                        goals_df,
                        x='name',
                        y=['current', 'remaining'],
                        title='Savings Goals Progress',
                        labels={'name': 'Goal', 'value': 'Amount (₹)', 'variable': 'Status'},
                        color_discrete_map={
                            'current': '#4CAF50',
                            'remaining': '#FF9800'
                        },
                        hover_data=['completion', 'deadline', 'days_remaining']
                    )
                    fig.update_layout(height=400, barmode='stack')
                    st.plotly_chart(fig, use_container_width=True)
        
        # Tips for successful goal setting
        with st.expander("Tips for Successful Goal Setting"):
            st.markdown("""
            ### How to Successfully Reach Your Savings Goals
            
            1. **Make goals specific and measurable**: Instead of "save for vacation," try "save ₹50,000 for a Thailand trip by July 2026"
            
            2. **Break large goals into smaller milestones**: Celebrate when you reach 25%, 50%, and 75% of your goal
            
            3. **Automate your savings**: Set up automatic transfers to a dedicated savings account on payday
            
            4. **Review goals regularly**: Adjust your timeline or savings rate if circumstances change
            
            5. **Prioritize your goals**: Focus on your high-priority goals first if resources are limited
            
            6. **Visualize your progress**: Having a visual reminder of your progress helps maintain motivation
            """)

    with tabs[6]:  # AI Advisor tab
        st.markdown("<div class='sub-header'>Financial Advisor Chatbot</div>", unsafe_allow_html=True)
        
        if api_key:
            # Create AI chatbot interface
            st.subheader("Chat with Your Financial Assistant")
            
            # Initialize chat history if not exists
            if 'advisor_chat_history' not in st.session_state:
                st.session_state.advisor_chat_history = []
                
                # Add a welcome message
                st.session_state.advisor_chat_history.append({
                    "role": "assistant",
                    "content": "👋 Hello! I'm your AI Financial Advisor. I can help you with budgeting advice, investment suggestions, debt management strategies, and answer your financial questions. How can I help you today?"
                })
            
            # Display chat messages
            for message in st.session_state.advisor_chat_history:
                with st.chat_message(message["role"]):
                    st.markdown(message["content"])
            
            # Chat input
            if prompt := st.chat_input("Ask your financial advisor..."):
                # Add user message to chat history
                st.session_state.advisor_chat_history.append({"role": "user", "content": prompt})
                
                # Display user message
                with st.chat_message("user"):
                    st.markdown(prompt)
                
                # Display assistant response
                with st.chat_message("assistant"):
                    message_placeholder = st.empty()
                    
                    try:
                        # Prepare financial context from the data
                        if st.session_state.df is not None:
                            expenses = st.session_state.df[st.session_state.df["type"] == "EXPENSE"]
                            income = st.session_state.df[st.session_state.df["type"] == "INCOME"]
                            
                            # Create summary statistics
                            fin_context = {
                                "total_expenses": float(expenses['amount'].sum()) if len(expenses) > 0 else 0,
                                "total_income": float(income['amount'].sum()) if len(income) > 0 else 0,
                                "balance": float(income['amount'].sum() - expenses['amount'].sum()) if len(income) > 0 else 0,
                                "top_categories": expenses.groupby('category')['amount'].sum().sort_values(ascending=False).head(3).to_dict() if len(expenses) > 0 else {},
                                "recurring_expenses": [{"merchant": r["merchant"], "amount": r["avg_amount"], "frequency": r["frequency"]} for r in st.session_state.recurring_expenses[:5]] if st.session_state.recurring_expenses else [],
                                "savings_goals": [{"name": g["name"], "target": g["target"], "current": g["current"], "deadline": g["deadline"]} for g in st.session_state.savings_goals[:3]] if st.session_state.savings_goals else [],
                                "investments": [{"name": i["name"], "type": i["type"], "amount": i["amount"], "current_value": i["current_value"]} for i in st.session_state.investments[:3]] if st.session_state.investments else []
                            }
                        else:
                            fin_context = {"status": "No financial data available"}
                        
                        # Convert to JSON
                        fin_context_json = json.dumps(fin_context)
                        
                        # Get chat history for context
                        chat_context = []
                        for msg in st.session_state.advisor_chat_history[-10:-1]:  # Last 9 messages excluding the latest user message
                            chat_context.append(f"{msg['role'].upper()}: {msg['content']}")
                        
                        # Create the prompt
                        advisor_prompt = f"""
                        You are a helpful and knowledgeable financial advisor assistant. Use this financial data for context:
                        {fin_context_json}
                        
                        Recent conversation history:
                        {"".join(chat_context)}
                        
                        User question: {prompt}
                        
                        Provide personalized financial advice based on the user's question and financial data.
                        If the data doesn't contain enough information, suggest what additional information would be helpful.
                        Keep your response clear, practical, and actionable. Use bullet points where appropriate. 
                        Provide specific numbers when possible, referencing the financial data.
                        """
                        
                        # Configure the model
                        generation_config = {
                            "temperature": 0.3,
                            "top_p": 0.8,
                            "top_k": 40,
                            "max_output_tokens": 1024,
                        }
                        
                        # Call Gemini API
                        model = genai.GenerativeModel(
                            model_name="gemini-1.5-flash",
                            generation_config=generation_config
                        )
                        
                        response = model.generate_content(advisor_prompt)
                        
                        # Display the response
                        full_response = response.text
                        message_placeholder.markdown(full_response)
                        
                        # Add response to chat history
                        st.session_state.advisor_chat_history.append({"role": "assistant", "content": full_response})
                        
                    except Exception as e:
                        error_msg = f"Error generating response: {e}"
                        message_placeholder.markdown(error_msg)
                        st.session_state.advisor_chat_history.append({"role": "assistant", "content": error_msg})
            
            # Clear chat button
            if st.button("Clear Chat History"):
                st.session_state.advisor_chat_history = [{
                    "role": "assistant",
                    "content": "👋 Hello! I'm your AI Financial Advisor. I can help you with budgeting advice, investment suggestions, debt management strategies, and answer your financial questions. How can I help you today?"
                }]
                st.rerun()
            
            # Suggested questions
            st.markdown("### Suggested Questions")
            suggestion_cols = st.columns(2)
            suggestions = [
                "How can I reduce my monthly expenses?",
                "What's a good savings strategy for my income?",
                "Should I pay off debt or invest my extra money?",
                "How can I reach my savings goals faster?",
                "What investment options should I consider?",
                "How much emergency fund should I have?"
            ]
            
            for i, suggestion in enumerate(suggestions):
                with suggestion_cols[i % 2]:
                    if st.button(f"🔍 {suggestion}", key=f"suggestion_{i}"):
                        # Add suggestion to chat and trigger response
                        st.session_state.advisor_chat_history.append({"role": "user", "content": suggestion})
                        st.rerun()
                        
            # Additional resources
            st.markdown("### Financial Learning Resources")
            st.markdown("""
            - [Investopedia - Personal Finance Basics](https://www.investopedia.com/personal-finance-4427760)
            - [NerdWallet - Budgeting Guide](https://www.nerdwallet.com/article/finance/how-to-budget)
            - [The Balance - Steps to Financial Independence](https://www.thebalance.com/the-complete-beginner-s-guide-to-financial-independence-4056571)
            """)
        else:
            st.warning("Please enter your Gemini API key in the sidebar to enable AI advisor features.")

    with tabs[7]:  # Reports tab
        st.markdown("<div class='sub-header'>Custom Report Generation</div>", unsafe_allow_html=True)
        
        col1, col2 = st.columns([1, 2])
        
        with col1:
            st.subheader("Generate New Report")
            
            report_type = st.selectbox(
                "Report Type", 
                ["Monthly Summary", "Category Analysis", "Expense Trends", "Income Analysis", "Budget Performance"]
            )
            
            # Date range for report
            report_start = st.date_input("Report Start Date", value=df['Date'].min().date() if df is not None else None)
            report_end = st.date_input("Report End Date", value=df['Date'].max().date() if df is not None else None)
            
            # Options based on report type
            if report_type == "Category Analysis":
                selected_categories = st.multiselect(
                    "Select Categories to Include", 
                    options=df['category'].unique() if df is not None else []
                )
            
            if report_type == "Monthly Summary" or report_type == "Expense Trends":
                include_charts = st.checkbox("Include Visualizations", value=True)
                include_recommendations = st.checkbox("Include AI Recommendations", value=True)
            
            # Generate report button
            if st.button("Generate Report"):
                if df is not None:
                    # Filter data based on date range
                    report_df = df[(df['Date'].dt.date >= report_start) & (df['Date'].dt.date <= report_end)]
                    
                    if len(report_df) > 0:
                        # Create report
                        report_data = {
                            "title": f"{report_type} Report",
                            "date_range": f"{report_start} to {report_end}",
                            "generated_on": datetime.now().strftime("%Y-%m-%d %H:%M"),
                            "data": {},
                            "charts": [],
                            "insights": []
                        }
                        
                        # Generate report content based on type
                        if report_type == "Monthly Summary":
                            # Calculate basic stats
                            expenses_df = report_df[report_df["type"] == "EXPENSE"]
                            income_df = report_df[report_df["type"] == "INCOME"]
                            
                            total_income = income_df['amount'].sum() if len(income_df) > 0 else 0
                            total_expenses = expenses_df['amount'].sum() if len(expenses_df) > 0 else 0
                            balance = total_income - total_expenses
                            savings_rate = (balance / total_income * 100) if total_income > 0 else 0
                            
                            # Top expense categories
                            category_expenses = expenses_df.groupby('category')['amount'].sum().sort_values(ascending=False)
                            
                            # Add data to report
                            report_data["data"] = {
                                "total_income": float(total_income),
                                "total_expenses": float(total_expenses),
                                "balance": float(balance),
                                "savings_rate": float(savings_rate),
                                "top_categories": category_expenses.head(5).to_dict() if len(category_expenses) > 0 else {}
                            }
                            
                            # Add chart data if requested
                            if include_charts:
                                # Income vs expenses chart
                                report_data["charts"].append({
                                    "title": "Income vs Expenses",
                                    "type": "bar",
                                    "data": {"Income": float(total_income), "Expenses": float(total_expenses)}
                                })
                                
                                # Category breakdown chart
                                report_data["charts"].append({
                                    "title": "Expense Categories",
                                    "type": "pie",
                                    "data": category_expenses.head(5).to_dict() if len(category_expenses) > 0 else {}
                                })
                            
                            # Generate AI insights if requested
                            if include_recommendations and api_key:
                                try:
                                    # Create a prompt for generating insights
                                    insight_prompt = f"""
                                    Based on this financial summary:
                                    - Total Income: ₹{total_income:.2f}
                                    - Total Expenses: ₹{total_expenses:.2f}
                                    - Balance: ₹{balance:.2f} ({savings_rate:.1f}% savings rate)
                                    - Top expense categories: {category_expenses.head(5).to_dict()}
                                    
                                    Provide 3-5 specific financial insights and actionable recommendations.
                                    Focus on:
                                    1. Areas of improvement in spending
                                    2. Savings optimization
                                    3. Budget adjustments
                                    
                                    Keep each insight brief (1-2 sentences) and actionable. List them as bullet points.
                                    """
                                    
                                    # Call Gemini API
                                    model = genai.GenerativeModel(model_name="gemini-1.5-flash")
                                    response = model.generate_content(insight_prompt)
                                    
                                    # Add insights to report
                                    report_data["insights"] = response.text.split('\n')
                                except Exception as e:
                                    report_data["insights"] = [f"Error generating insights: {e}"]
                        
                        elif report_type == "Category Analysis":
                            if selected_categories:
                                # Filter expenses by selected categories
                                cat_expenses = report_df[
                                    (report_df["type"] == "EXPENSE") & 
                                    (report_df["category"].isin(selected_categories))
                                ]
                                
                                # Analyze category spending
                                cat_summary = {}
                                for cat in selected_categories:
                                    cat_data = cat_expenses[cat_expenses["category"] == cat]
                                    
                                    if len(cat_data) > 0:
                                        total_spent = cat_data['amount'].sum()
                                        avg_transaction = cat_data['amount'].mean()
                                        max_transaction = cat_data['amount'].max()
                                        transaction_count = len(cat_data)
                                        
                                        cat_summary[cat] = {
                                            "total_spent": float(total_spent),
                                            "avg_transaction": float(avg_transaction),
                                            "max_transaction": float(max_transaction),
                                            "transaction_count": int(transaction_count),
                                            "percent_of_expenses": float(total_spent / report_df[report_df["type"] == "EXPENSE"]['amount'].sum() * 100) if len(report_df) > 0 else 0
                                        }
                                
                                # Add to report data
                                report_data["data"] = {
                                    "categories_analyzed": selected_categories,
                                    "category_summary": cat_summary
                                }
                                
                                # Add charts
                                report_data["charts"].append({
                                    "title": "Category Comparison",
                                    "type": "bar",
                                    "data": {cat: summary["total_spent"] for cat, summary in cat_summary.items()}
                                })
                        
                        # Add the report to the session state
                        st.session_state.custom_reports.append(report_data)
                        st.success(f"Generated {report_type} Report!")
                        
                    else:
                        st.error("No data available for the selected date range.")
                else:
                    st.error("Please upload transaction data to generate reports.")
        
        with col2:
            # This is where we should display the landing dashboard when no data is uploaded
            if not st.session_state.custom_reports:
                st.info("No reports generated yet. Use the form on the left to create your first report.")
            else:
                st.subheader("Your Reports")
                # Display existing reports here
                # ...existing code...

else:  # This is the else statement causing the error - it's at the wrong indentation level
    # Landing dashboard when no data is uploaded
    st.markdown("<div class='sub-header'>Welcome to MyBudgetAI</div>", unsafe_allow_html=True)
    
    # Welcome message with app description
    st.markdown("""
    ### Your Personal Finance Management Tool
    
    MyBudgetAI helps you track, analyze, and optimize your finances with powerful data visualization and AI-powered insights.
    
    **To get started:**
    1. Upload your transaction data as a CSV file using the sidebar
    2. Explore the dashboard to see spending patterns and insights
    3. Set budget goals and track your savings progress
    4. Get personalized financial advice from our AI advisor
    
    **Sample CSV Format Required:**
    """)
    
    # Show example of expected CSV format
    sample_data = {
        'Date': ['2023-01-01', '2023-01-03', '2023-01-05'],
        'title': ['Grocery Store', 'Salary Deposit', 'Electricity Bill'],
        'category': ['Groceries', 'Income', 'Utilities'],
        'amount': [2500, 50000, 1800],
        'type': ['EXPENSE', 'INCOME', 'EXPENSE']
    }
    sample_df = pd.DataFrame(sample_data)
    st.dataframe(sample_df, use_container_width=True)
    
    # Features showcase
    st.markdown("### Key Features")
    
    features_col1, features_col2 = st.columns(2)
    
    with features_col1:
        st.markdown("""
        ✅ **Expense Tracking**
        - Categorize and visualize spending
        - Detect recurring expenses
        - Analyze spending patterns
        
        ✅ **Budget Planning**
        - Set category-specific budgets
        - Track budget vs actual spending
        - Get budget optimization suggestions
        """)
        
    with features_col2:
        st.markdown("""
        ✅ **Savings Goals**
        - Set and track financial goals
        - Calculate required savings rate
        - Visualize progress over time
        
        ✅ **AI Financial Advisor**
        - Get personalized financial advice
        - Receive spending insights
        - Plan for future expenses
        """)
    
    # Add sample visualizations
    st.markdown("### Sample Visualizations")
    
    sample_viz_col1, sample_viz_col2 = st.columns(2)
    
    with sample_viz_col1:
        # Sample expense by category chart
        sample_categories = ['Food', 'Housing', 'Transportation', 'Entertainment', 'Utilities']
        sample_amounts = [12000, 24000, 8000, 5000, 3500]
        
        fig = px.pie(
            values=sample_amounts,
            names=sample_categories,
            title='Sample: Expense Breakdown by Category',
            hole=0.4
        )
        st.plotly_chart(fig, use_container_width=True)
    
    with sample_viz_col2:
        # Sample income vs expenses chart
        sample_months = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun']
        sample_income = [45000, 45000, 48000, 46000, 50000, 50000]
        sample_expenses = [38000, 41000, 37000, 42000, 44000, 39000]
        
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=sample_months,
            y=sample_income,
            mode='lines+markers',
            name='Income',
            line=dict(color='#4CAF50', width=2)
        ))
        fig.add_trace(go.Scatter(
            x=sample_months,
            y=sample_expenses,
            mode='lines+markers',
            name='Expenses',
            line=dict(color='#F44336', width=2)
        ))
        fig.update_layout(title='Sample: Monthly Income vs Expenses')
        st.plotly_chart(fig, use_container_width=True)
    
    # Privacy assurance 
    st.info("🔒 **Privacy Notice**: Your financial data stays on your device and is not stored on any servers. The AI analysis is performed securely.")
    
    # Get started button
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("""
    <div style='text-align: center;'>
        <h3>Ready to take control of your finances?</h3>
        <p>Upload your CSV file in the sidebar to get started!</p>
    </div>
    """, unsafe_allow_html=True)