# MyBudgetAI - Smart Financial Assistant 💰

A comprehensive personal finance management tool built with Streamlit that helps you track, analyze, and optimize your finances with powerful data visualization and AI-powered insights.

## 🌟 Features

### 📊 Dashboard
- **Transaction Overview**: Search and filter through all your transactions
- **Real-time Metrics**: Track total expenses, income, and balance
- **Recurring Expense Detection**: Automatically identifies recurring payments
- **Visual Analytics**: Interactive charts showing spending patterns over time

### 💸 Expense Analysis
- **Top Expenses Tracking**: See your highest spending transactions
- **Category Breakdown**: Detailed analysis by spending category
- **Weekly Patterns**: Understand your spending habits by day of week
- **Month-over-Month Comparison**: Track category spending trends
- **Sentiment Analysis**: Analyze transaction sentiment patterns

### 💰 Income Analysis
- **Income Sources**: Visualize all income streams
- **Income Trends**: Track monthly income patterns
- **Income vs Expenses**: Compare earnings against spending

### 🔮 Forecasting & Budgeting
- **Expense Forecasting**: AI-powered predictions for future expenses
- **Budget Planning**: Set and track budgets by category
- **Visual Comparisons**: See actual spending vs. budget goals

### 💹 Investment Portfolio
- **Portfolio Tracking**: Monitor all your investments in one place
- **Performance Analysis**: Track gains/losses and returns
- **Allocation Visualization**: See your investment distribution

### 🎯 Savings Goals
- **Goal Setting**: Create and track multiple savings goals
- **Progress Tracking**: Visual progress bars for each goal
- **Smart Calculations**: Automatic monthly savings recommendations

### 🤖 AI Financial Advisor
- **Chat Interface**: Ask questions about your finances
- **Personalized Advice**: Get tailored recommendations based on your data
- **Context-Aware**: AI understands your spending patterns and goals

### 📝 Custom Reports
- **Report Generation**: Create detailed financial reports
- **Multiple Report Types**: Monthly summaries, category analysis, and more
- **AI Insights**: Get automated insights and recommendations

## 🚀 Getting Started

### Prerequisites
- Python 3.8 or higher
- pip (Python package installer)

### Installation

1. Clone the repository:
```bash
git clone https://github.com/Omzee15/Finance-Analysis.git
cd Finance-Analysis
```

2. Create a virtual environment:
```bash
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

4. Set up your Google Gemini API key:
   - Get your API key from [Google AI Studio](https://makersuite.google.com/app/apikey)
   - Create a `.streamlit/secrets.toml` file:
   ```toml
   GEMINI_API_KEY = "your-api-key-here"
   ```

5. Run the application:
```bash
streamlit run app.py
```

The app will open in your default browser at `http://localhost:8501`

## 📊 Sample Data Format

Your CSV file should contain the following columns:
- `Date`: Transaction date (YYYY-MM-DD format)
- `title`: Transaction description
- `category`: Expense/Income category
- `amount`: Transaction amount
- `type`: EXPENSE or INCOME
- `account`: Account name (optional)

Example:
```csv
Date,title,category,account,amount,currency,type
2024-08-11,Grocery Shopping,Food & Drinks,Cash,2500.00,INR,EXPENSE
2024-08-10,Salary,Income,Bank,50000.00,INR,INCOME
```

## 🌐 Deployment

### Deploy to Streamlit Cloud (Free)

1. Push your code to GitHub (ensure `.streamlit/secrets.toml` is in `.gitignore`)
2. Go to [share.streamlit.io](https://share.streamlit.io/)
3. Sign in with GitHub
4. Click "New app"
5. Select your repository, branch, and main file (`app.py`)
6. Add your API key in the Streamlit Cloud secrets section
7. Click "Deploy"!

### Other Deployment Options
- **Heroku**: Platform-as-a-Service with free tier
- **AWS EC2**: Full control with EC2 instances
- **Google Cloud Run**: Serverless container deployment
- **Railway**: Simple deployment with automatic HTTPS

## 🛠️ Technologies Used

- **Streamlit**: Web application framework
- **Pandas**: Data manipulation and analysis
- **Plotly**: Interactive visualizations
- **Google Gemini AI**: AI-powered financial advice
- **Matplotlib & Seaborn**: Data visualization
- **TextBlob**: Sentiment analysis

## 📝 License

This project is open source and available under the MIT License.

## 🤝 Contributing

Contributions, issues, and feature requests are welcome! Feel free to check the issues page.

## 👤 Author

**Omzee15**
- GitHub: [@Omzee15](https://github.com/Omzee15)

## 🙏 Acknowledgments

- Thanks to Streamlit for the amazing framework
- Google for the Gemini AI API
- The open-source community for various libraries used

---

**Note**: This application processes your financial data locally. For the AI features, transaction summaries (not raw data) are sent to Google's Gemini API. Always keep your API keys secure and never commit them to version control.
