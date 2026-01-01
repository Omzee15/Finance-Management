import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from datetime import datetime
import os

def load_bank_statement(csv_path):
    """Load bank statement CSV file into a pandas DataFrame."""
    try:
        # Try to read the CSV file
        df = pd.read_csv(csv_path)
        print(f"Successfully loaded CSV with {len(df)} transactions.")
        print("Column headers:", df.columns.tolist())
        return df
    except Exception as e:
        print(f"Error loading CSV file: {e}")
        return None

def preprocess_data(df):
    """Preprocess the bank statement data for analysis."""
    # Make a copy to avoid modifying the original
    df = df.copy()
    
    # Determine the date column by checking common bank statement date column names
    date_columns = [col for col in df.columns if 'date' in col.lower() or 'time' in col.lower()]
    if date_columns:
        date_col = date_columns[0]
        print(f"Using '{date_col}' as date column")
    else:
        # If no obvious date column, try to infer from the data
        for col in df.columns:
            try:
                pd.to_datetime(df[col], errors='raise')
                date_col = col
                print(f"Inferred '{date_col}' as date column")
                break
            except:
                continue
        else:
            print("No date column found. Please specify the date column.")
            return None
    
    # Convert date column to datetime
    try:
        df[date_col] = pd.to_datetime(df[date_col])
        df['Month'] = df[date_col].dt.month_name()
        df['Year'] = df[date_col].dt.year
        df['YearMonth'] = df[date_col].dt.strftime('%Y-%m')
    except Exception as e:
        print(f"Error converting date column: {e}")
        return None
    
    # Identify amount column (look for numeric columns that might represent transaction amounts)
    amount_columns = []
    for col in df.columns:
        if col.lower() in ['amount', 'transaction amount', 'debit', 'credit', 'transaction']:
            amount_columns.append(col)
        elif df[col].dtype in [np.float64, np.int64]:
            # Check if this looks like a monetary column
            if df[col].min() < 0 or any('$' in str(x) for x in df[col].head().astype(str)):
                amount_columns.append(col)
    
    if amount_columns:
        amount_col = amount_columns[0]
        print(f"Using '{amount_col}' as transaction amount column")
        
        # Try to convert to numeric if not already
        try:
            if df[amount_col].dtype not in [np.float64, np.int64]:
                df[amount_col] = df[amount_col].replace('[\$,)]', '', regex=True)
                df[amount_col] = df[amount_col].replace('[(]', '-', regex=True)
                df[amount_col] = pd.to_numeric(df[amount_col])
        except Exception as e:
            print(f"Warning: Could not convert amount column to numeric: {e}")
    else:
        print("No transaction amount column identified.")
        return None
    
    # Try to identify description or merchant column
    desc_columns = [col for col in df.columns if col.lower() in ['description', 'merchant', 'payee', 'memo', 'particulars', 'narrative']]
    if desc_columns:
        desc_col = desc_columns[0]
        print(f"Using '{desc_col}' as description column")
        df['Description'] = df[desc_col]
    else:
        # Use the first text column that's not a date
        text_cols = [col for col in df.columns if df[col].dtype == object and col != date_col]
        if text_cols:
            desc_col = text_cols[0]
            print(f"Using '{desc_col}' as description column")
            df['Description'] = df[desc_col]
        else:
            print("No description column found.")
            df['Description'] = "Unknown"
    
    # Create a clean DataFrame for analysis
    analysis_df = pd.DataFrame({
        'Date': df[date_col],
        'Amount': df[amount_col],
        'Description': df['Description'],
        'Month': df['Month'],
        'Year': df['Year'],
        'YearMonth': df['YearMonth']
    })
    
    # Categorize transactions (simplified version)
    analysis_df['Category'] = categorize_transactions(analysis_df['Description'])
    
    # Handle the case where there might be no negative values in the amount column
    # If there are no expenses, we'll treat small values as expenses for visualization purposes
    if not any(analysis_df['Amount'] < 0):
        print("\nWARNING: No negative values found in the amount column.")
        print("Assuming all transactions are positive and treating all transactions as expenses.")
        # Create a copy with the sign flipped for visualization purposes
        analysis_df['Direction'] = 'Expense'
        # Mark the largest transactions as income
        median_amount = analysis_df['Amount'].median()
        analysis_df.loc[analysis_df['Amount'] > median_amount * 5, 'Direction'] = 'Income'
    else:
        # Normal case - negative values are expenses, positive are income
        analysis_df['Direction'] = np.where(analysis_df['Amount'] < 0, 'Expense', 'Income')
    
    return analysis_df

def categorize_transactions(descriptions):
    """Categorize transactions based on description keywords."""
    categories = []
    
    for desc in descriptions:
        desc = str(desc).lower()
        
        # Define category rules
        if any(word in desc for word in ['grocery', 'supermarket', 'food', 'market', 'walmart', 'target', 'costco']):
            categories.append('Groceries')
        elif any(word in desc for word in ['restaurant', 'café', 'coffee', 'pizza', 'burger', 'takeout', 'food delivery', 'doordash', 'ubereats']):
            categories.append('Dining Out')
        elif any(word in desc for word in ['amazon', 'ebay', 'etsy', 'online purchase', 'shopping']):
            categories.append('Shopping')
        elif any(word in desc for word in ['uber', 'lyft', 'taxi', 'train', 'transit', 'subway', 'bus', 'gas', 'fuel', 'parking']):
            categories.append('Transportation')
        elif any(word in desc for word in ['netflix', 'spotify', 'hulu', 'disney', 'subscription', 'prime']):
            categories.append('Subscriptions')
        elif any(word in desc for word in ['rent', 'mortgage', 'hoa', 'housing']):
            categories.append('Housing')
        elif any(word in desc for word in ['insurance', 'medical', 'doctor', 'hospital', 'pharmacy', 'health']):
            categories.append('Healthcare')
        elif any(word in desc for word in ['utility', 'electric', 'water', 'gas', 'power', 'internet', 'phone', 'cable']):
            categories.append('Utilities')
        elif any(word in desc for word in ['salary', 'payroll', 'deposit', 'income', 'interest']):
            categories.append('Income')
        elif any(word in desc for word in ['entertainment', 'movie', 'cinema', 'theater', 'concert', 'event']):
            categories.append('Entertainment')
        elif any(word in desc for word in ['travel', 'hotel', 'flight', 'airbnb', 'vacation']):
            categories.append('Travel')
        else:
            categories.append('Other')
    
    return categories

def analyze_spending(df):
    """Analyze spending patterns and generate insights."""
    # Handle the case where we're treating all transactions as expenses
    if not any(df['Amount'] < 0):
        expenses = df[df['Direction'] == 'Expense'].copy()
        income = df[df['Direction'] == 'Income'].copy()
    else:
        # Normal case - negative values are expenses, positive are income
        expenses = df[df['Amount'] < 0].copy()
        expenses['Amount'] = expenses['Amount'].abs()  # Convert to positive for analysis
        income = df[df['Amount'] > 0].copy()
    
    # Overview stats
    total_expenses = expenses['Amount'].sum() if not expenses.empty else 0
    total_income = income['Amount'].sum() if not income.empty else 0
    
    print("\n=== FINANCIAL SUMMARY ===")
    print(f"Total Income: ${total_income:.2f}")
    print(f"Total Expenses: ${total_expenses:.2f}")
    print(f"Net Savings: ${total_income - total_expenses:.2f}")
    
    # Category analysis
    if not expenses.empty:
        category_spending = expenses.groupby('Category')['Amount'].agg(['sum', 'count']).sort_values('sum', ascending=False)
        category_spending['percentage'] = category_spending['sum'] / total_expenses * 100 if total_expenses > 0 else 0
        
        print("\n=== SPENDING BY CATEGORY ===")
        for category, data in category_spending.iterrows():
            print(f"{category}: ${data['sum']:.2f} ({data['percentage']:.1f}%) - {data['count']} transactions")
    else:
        print("\nNo expense transactions found for category analysis.")
        # Create an empty dataframe with the right structure for later use
        category_spending = pd.DataFrame(columns=['sum', 'count', 'percentage'])
    
    # Monthly analysis
    if not expenses.empty:
        monthly_spending = expenses.groupby('YearMonth')['Amount'].sum().reset_index()
        monthly_spending['YearMonth'] = pd.to_datetime(monthly_spending['YearMonth'] + '-01')
    else:
        # Create an empty dataframe with the right structure
        monthly_spending = pd.DataFrame(columns=['YearMonth', 'Amount'])
    
    return {
        'total_expenses': total_expenses,
        'total_income': total_income,
        'category_spending': category_spending,
        'monthly_spending': monthly_spending,
        'expenses_df': expenses,
        'income_df': income
    }

def create_visualizations(analysis_results, output_dir='visualizations'):
    """Create and save visualizations based on analysis results."""
    # Create output directory if it doesn't exist
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    # Set style
    plt.style.use('ggplot')
    sns.set_palette("muted")
    
    # Check if we have expense data
    has_expenses = not analysis_results['expenses_df'].empty
    has_income = not analysis_results['income_df'].empty
    
    # Initialize a dictionary to store visualization paths
    viz_paths = {}
    
    # 1. Spending by Category (Pie Chart)
    if has_expenses and not analysis_results['category_spending'].empty:
        plt.figure(figsize=(12, 8))
        category_data = analysis_results['category_spending']
        
        # If there are too many categories, combine small ones
        if len(category_data) > 7:
            # Get top 6 categories
            top_categories = category_data.nlargest(6, 'sum')
            # Combine the rest
            other_sum = category_data.iloc[6:]['sum'].sum() if len(category_data) > 6 else 0
            other_count = category_data.iloc[6:]['count'].sum() if len(category_data) > 6 else 0
            
            # Create new dataframe with top categories and 'Other'
            reduced_data = pd.DataFrame(top_categories)
            reduced_data.loc['Other'] = [other_sum, other_count, other_sum / analysis_results['total_expenses'] * 100 if analysis_results['total_expenses'] > 0 else 0]
        else:
            reduced_data = category_data
        
        plt.pie(reduced_data['sum'], 
                labels=reduced_data.index, 
                autopct='%1.1f%%',
                startangle=90,
                shadow=False,
                wedgeprops={'edgecolor': 'white'})
        plt.axis('equal')
        plt.title('Spending by Category', fontsize=16)
        plt.savefig(f"{output_dir}/spending_by_category_pie.png", bbox_inches='tight')
        plt.close()
        viz_paths['pie_chart'] = f"{output_dir}/spending_by_category_pie.png"
    else:
        print("Not enough expense data to create pie chart.")
    
    # 2. Category Spending (Bar Chart)
    if has_expenses and not analysis_results['category_spending'].empty:
        plt.figure(figsize=(14, 8))
        reduced_data = analysis_results['category_spending']
        sns.barplot(x=reduced_data.index, y='sum', data=reduced_data)
        plt.title('Spending by Category', fontsize=16)
        plt.xlabel('Category', fontsize=12)
        plt.ylabel('Amount ($)', fontsize=12)
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        plt.savefig(f"{output_dir}/spending_by_category_bar.png", bbox_inches='tight')
        plt.close()
        viz_paths['bar_chart'] = f"{output_dir}/spending_by_category_bar.png"
    else:
        print("Not enough expense data to create bar chart.")
    
    # 3. Monthly Spending Trend
    if has_expenses and not analysis_results['monthly_spending'].empty and len(analysis_results['monthly_spending']) > 0:
        plt.figure(figsize=(14, 8))
        monthly_data = analysis_results['monthly_spending']
        plt.plot(monthly_data['YearMonth'], monthly_data['Amount'], marker='o', linestyle='-', linewidth=2)
        plt.title('Monthly Spending Trend', fontsize=16)
        plt.xlabel('Month', fontsize=12)
        plt.ylabel('Total Spending ($)', fontsize=12)
        plt.grid(True, linestyle='--', alpha=0.7)
        plt.tight_layout()
        plt.savefig(f"{output_dir}/monthly_spending_trend.png", bbox_inches='tight')
        plt.close()
        viz_paths['trend_chart'] = f"{output_dir}/monthly_spending_trend.png"
    else:
        print("Not enough data to create monthly spending trend chart.")
    
    # 4. Category Spending by Month (Heatmap)
    if has_expenses and len(analysis_results['expenses_df']) > 0:
        expenses_df = analysis_results['expenses_df']
        # Check if we have data with multiple months and categories
        if len(expenses_df['YearMonth'].unique()) > 1 and len(expenses_df['Category'].unique()) > 1:
            monthly_cat_spending = expenses_df.pivot_table(
                index='Category', 
                columns=expenses_df['Date'].dt.strftime('%Y-%m'),
                values='Amount', 
                aggfunc='sum',
                fill_value=0
            )
            
            plt.figure(figsize=(16, 10))
            sns.heatmap(monthly_cat_spending, cmap='YlGnBu', annot=True, fmt='.0f', linewidths=.5)
            plt.title('Category Spending by Month', fontsize=16)
            plt.ylabel('Category', fontsize=12)
            plt.xlabel('Month', fontsize=12)
            plt.tight_layout()
            plt.savefig(f"{output_dir}/category_by_month_heatmap.png", bbox_inches='tight')
            plt.close()
            viz_paths['heatmap'] = f"{output_dir}/category_by_month_heatmap.png"
        else:
            print("Not enough data to create category by month heatmap (need multiple months and categories).")
    else:
        print("Not enough expense data to create heatmap.")
    
    # 5. Income vs. Expenses by Month
    if has_expenses and has_income:
        income_by_month = analysis_results['income_df'].groupby(
            analysis_results['income_df']['Date'].dt.strftime('%Y-%m')
        )['Amount'].sum()
        
        expenses_by_month = analysis_results['expenses_df'].groupby(
            analysis_results['expenses_df']['Date'].dt.strftime('%Y-%m')
        )['Amount'].sum()
        
        # Check if we have data for multiple months
        if len(income_by_month) > 0 and len(expenses_by_month) > 0:
            # Combine into one DataFrame
            income_expense_df = pd.DataFrame({
                'Income': income_by_month,
                'Expenses': expenses_by_month
            }).fillna(0)
            
            income_expense_df['Savings'] = income_expense_df['Income'] - income_expense_df['Expenses']
            
            plt.figure(figsize=(14, 8))
            income_expense_df[['Income', 'Expenses']].plot(kind='bar', figsize=(14, 8))
            plt.title('Income vs. Expenses by Month', fontsize=16)
            plt.xlabel('Month', fontsize=12)
            plt.ylabel('Amount ($)', fontsize=12)
            plt.grid(True, alpha=0.3)
            plt.legend()
            plt.tight_layout()
            plt.savefig(f"{output_dir}/income_vs_expenses.png", bbox_inches='tight')
            plt.close()
            viz_paths['income_expenses'] = f"{output_dir}/income_vs_expenses.png"
            
            # 6. Savings Rate by Month
            plt.figure(figsize=(14, 8))
            
            # Calculate savings rate
            income_expense_df['Savings Rate (%)'] = (income_expense_df['Savings'] / income_expense_df['Income'] * 100).fillna(0)
            
            ax = income_expense_df['Savings Rate (%)'].plot(kind='bar', color='green', figsize=(14, 8))
            plt.title('Monthly Savings Rate', fontsize=16)
            plt.xlabel('Month', fontsize=12)
            plt.ylabel('Savings Rate (%)', fontsize=12)
            plt.grid(True, alpha=0.3)
            plt.axhline(y=20, color='r', linestyle='--', label='20% Savings Target')
            
            # Add value labels on top of each bar
            for i, v in enumerate(income_expense_df['Savings Rate (%)']):
                ax.text(i, v + 1, f"{v:.1f}%", ha='center', fontsize=10)
            
            plt.legend()
            plt.tight_layout()
            plt.savefig(f"{output_dir}/savings_rate.png", bbox_inches='tight')
            plt.close()
            viz_paths['savings_rate'] = f"{output_dir}/savings_rate.png"
        else:
            print("Not enough data to create income vs. expenses chart (need data for multiple months).")
    else:
        print("Not enough income and expense data to create comparison charts.")
    
    # 7. Transaction Count by Category
    if has_expenses or has_income:
        all_transactions = pd.concat([analysis_results['expenses_df'], analysis_results['income_df']])
        if not all_transactions.empty:
            plt.figure(figsize=(14, 8))
            transaction_counts = all_transactions.groupby('Category').size().sort_values(ascending=False)
            transaction_counts.plot(kind='bar', color='skyblue')
            plt.title('Number of Transactions by Category', fontsize=16)
            plt.xlabel('Category', fontsize=12)
            plt.ylabel('Number of Transactions', fontsize=12)
            plt.xticks(rotation=45, ha='right')
            plt.tight_layout()
            plt.savefig(f"{output_dir}/transaction_count_by_category.png", bbox_inches='tight')
            plt.close()
            viz_paths['transaction_count'] = f"{output_dir}/transaction_count_by_category.png"
    
    # 8. Transaction Distribution by Amount
    if has_expenses or has_income:
        all_transactions = pd.concat([analysis_results['expenses_df'], analysis_results['income_df']])
        if not all_transactions.empty:
            plt.figure(figsize=(14, 8))
            # Filter out extreme outliers for better visualization
            q1 = all_transactions['Amount'].quantile(0.01)
            q3 = all_transactions['Amount'].quantile(0.99)
            filtered_transactions = all_transactions[(all_transactions['Amount'] >= q1) & (all_transactions['Amount'] <= q3)]
            
            sns.histplot(filtered_transactions['Amount'], bins=30, kde=True)
            plt.title('Distribution of Transaction Amounts', fontsize=16)
            plt.xlabel('Amount ($)', fontsize=12)
            plt.ylabel('Frequency', fontsize=12)
            plt.tight_layout()
            plt.savefig(f"{output_dir}/transaction_distribution.png", bbox_inches='tight')
            plt.close()
            viz_paths['transaction_distribution'] = f"{output_dir}/transaction_distribution.png"
    
    print(f"\nVisualizations saved to {output_dir} directory.")
    return viz_paths

def generate_ai_suggestions(analysis_results):
    """
    Simulate getting insights from Gemini API based on the spending analysis
    This function identifies trends and provides personalized suggestions
    """
    print("\n=== AI-POWERED FINANCIAL INSIGHTS AND SUGGESTIONS ===")
    
    # Extract key data points for analysis
    total_expenses = analysis_results['total_expenses']
    total_income = analysis_results['total_income']
    savings = total_income - total_expenses
    savings_rate = (savings / total_income * 100) if total_income > 0 else 0
    
    # Check if we have expense data
    has_expenses = not analysis_results['expenses_df'].empty
    
    # Get top spending categories if available
    if has_expenses and not analysis_results['category_spending'].empty:
        category_data = analysis_results['category_spending']
        top_categories = category_data.nlargest(3, 'sum') if len(category_data) >= 3 else category_data
    else:
        top_categories = pd.DataFrame()
    
    # SIMULATED AI RESPONSE
    print("\nBased on your spending patterns, here are some personalized insights:")
    
    # Overall financial health assessment
    print("\n1. FINANCIAL HEALTH OVERVIEW:")
    if not has_expenses:
        print("Your data shows only income transactions without expenses. This could indicate:")
        print("- You might be using separate accounts for expenses")
        print("- The data may be incomplete or contains only deposits")
        print("- The transactions might need to be re-categorized")
        print("\nConsider adding your expense data for a complete financial analysis.")
    else:
        if savings_rate >= 20:
            print(f"✅ Great job! Your savings rate of {savings_rate:.1f}% is excellent. Financial experts recommend saving at least 20% of income.")
        elif savings_rate >= 10:
            print(f"✓ You're saving {savings_rate:.1f}% of your income, which is a good start. Consider increasing to the recommended 20% if possible.")
        elif savings_rate > 0:
            print(f"⚠️ Your savings rate is {savings_rate:.1f}%, which is below the recommended 20%. Consider reviewing your budget.")
        else:
            print("❌ Your expenses exceed your income. This is an urgent financial warning sign that needs immediate attention.")
    
    # Category-specific insights
    if has_expenses and not top_categories.empty:
        print("\n2. SPENDING INSIGHTS:")
        for category, data in top_categories.iterrows():
            percentage = data['percentage']
            
            # Category-specific recommendations
            if category == 'Dining Out' and percentage > 15:
                print(f"🍔 Your spending on {category} ({percentage:.1f}% of expenses) is relatively high. Consider cooking at home more often.")
            
            elif category == 'Shopping' and percentage > 20:
                print(f"🛍️ {category} makes up {percentage:.1f}% of your spending. Try implementing a 48-hour rule before non-essential purchases.")
            
            elif category == 'Subscriptions' and percentage > 10:
                print(f"📱 You're spending {percentage:.1f}% on {category}. Review your subscriptions and cancel unused services.")
            
            elif category == 'Transportation' and percentage > 15:
                print(f"🚗 Transportation costs ({percentage:.1f}%) are significant. Consider carpooling, public transit, or optimizing routes.")
            
            elif category == 'Utilities' and percentage > 12:
                print(f"💡 Utility costs represent {percentage:.1f}% of spending. Look into energy-efficient appliances or usage habits.")
            
            else:
                print(f"📊 {category} represents {percentage:.1f}% of your total spending.")
    
    # Budget recommendations
    print("\n3. BUDGET RECOMMENDATIONS:")
    
    if has_expenses:
        # 50/30/20 rule check
        needs_categories = ['Housing', 'Groceries', 'Transportation', 'Utilities', 'Healthcare']
        wants_categories = ['Dining Out', 'Entertainment', 'Shopping', 'Travel', 'Subscriptions']
        
        needs_spending = sum(category_data.loc[cat]['sum'] for cat in needs_categories if cat in category_data.index)
        wants_spending = sum(category_data.loc[cat]['sum'] for cat in wants_categories if cat in category_data.index)
        
        needs_pct = needs_spending / total_expenses * 100 if total_expenses > 0 else 0
        wants_pct = wants_spending / total_expenses * 100 if total_expenses > 0 else 0
        savings_pct = savings_rate
        
        print("Based on the 50/30/20 budget rule:")
        print(f"- Needs: {needs_pct:.1f}% (recommended: 50%)")
        print(f"- Wants: {wants_pct:.1f}% (recommended: 30%)")
        print(f"- Savings: {savings_pct:.1f}% (recommended: 20%)")
        
        if wants_pct > 35:
            print("⚠️ Your 'wants' spending is above the recommended level. Consider cutting back on non-essential expenses.")
        
        if needs_pct > 60:
            print("⚠️ Your essential spending is high. Look for ways to reduce fixed costs like housing or recurring bills.")
    else:
        print("Cannot provide detailed budget recommendations without expense data.")
    
    # Actionable tips
    print("\n4. ACTIONABLE TIPS:")
    print("✓ Set up automatic transfers to savings accounts on payday")
    print("✓ Use cash back or rewards credit cards for regular purchases")
    print("✓ Consider refinancing high-interest debt")
    print("✓ Build an emergency fund covering 3-6 months of expenses")
    
    # Goal setting
    print("\n5. SUGGESTED FINANCIAL GOALS:")
    if not has_expenses:
        print("1️⃣ Short-term: Track all expenses to get a complete picture of your financial health")
    elif savings_rate < 10:
        print("1️⃣ Short-term: Increase savings rate to 10% within 3 months")
    elif savings_rate < 20:
        print("1️⃣ Short-term: Increase savings rate to 20% within 6 months")
    else:
        print("1️⃣ Short-term: Maintain your excellent savings rate")
    
    print("2️⃣ Mid-term: Build/maintain an emergency fund of 3-6 months of expenses")
    print("3️⃣ Long-term: Invest 15% of income for retirement")
    
    print("\nNOTE: These are automated suggestions. For personalized financial advice, consult with a qualified financial advisor.")

def analyze_bank_statement_with_gemini(csv_path):
    """
    Main function to analyze bank statement and generate visualizations.
    This also simulates calling to Gemini API for personalized suggestions.
    """
    print("Loading and analyzing bank statement...")
    df = load_bank_statement(csv_path)
    
    if df is None:
        return
    
    # Display sample of data
    print("\nSample of the loaded data:")
    print(df.head())
    
    # Preprocess data
    processed_df = preprocess_data(df)
    if processed_df is None:
        return
    
    # Analyze spending
    analysis_results = analyze_spending(processed_df)
    
    # Create visualizations
    viz_paths = create_visualizations(analysis_results)
    
    # Generate financial insights and suggestions (simulating Gemini API)
    generate_ai_suggestions(analysis_results)
    
    return analysis_results, viz_paths

if __name__ == "__main__":
    # This is where you would specify your CSV file path
    # For example:
    # csv_path = "bank_statement.csv"
    
    # For demonstration, let's use a placeholder
    csv_path = input("Enter the path to your bank statement CSV file: ")
    
    # Run the analysis
    analyze_bank_statement_with_gemini(csv_path)