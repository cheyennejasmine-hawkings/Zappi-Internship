import os
import pandas as pd
import openai
from tqdm import tqdm

# Fill this with the rich system message/professional summary from your data
system_message = """
Data Science Internship: Summary of Experience (4 Months)Core Expertise and Project HighlightsIn the first four months of my internship, I have taken two major projects from concept to near-completion, demonstrating proficiency in full-lifecycle data science, statistical rigor, and production-grade LLM engineering.1. Multimodal LLM Pipeline Engineering (The Zappi Categorization Engine)I developed a sophisticated, two-stage LLM-based system to classify advertising creative into granular product subcategories. This project directly addressed a core business need for higher-fidelity data organization:Multimodal Integration: Implemented and optimized a $\mathbf{multimodal}$ classification system by integrating external tools ($\mathbf{FFmpeg}$ for video frames and $\mathbf{Whisper}$ for audio transcription) to provide richer context to the $\mathbf{GPT}$-$5$-$\mathbf{Mini}$ model, improving the precision of subcategory assignment.Robustness and Data Integrity: Engineered the pipeline with built-in $\mathbf{heuristic}$ $\mathbf{matching}$ and $\mathbf{fuzzy}$ $\mathbf{scoring}$ to clean raw model output and resolve $\mathbf{ambiguity}$ between candidate categories, ensuring high data quality and stability. Implemented strict $\mathbf{data}$ $\mathbf{sanitization}$ to handle missing values ($\mathbf{pd.NA}$, $\mathbf{np.nan}$) for seamless API data flow.Production Readiness: Designed the pipeline to handle $\mathbf{transient}$ $\mathbf API$ $\mathbf{errors}$ using $\mathbf{exponential}$ $\mathbf{backoff}$ and $\mathbf{retries}$.2. Large-Scale Exploratory Data Analysis (Ad Performance & ROI)I conducted a comprehensive exploratory data analysis ($\mathbf{EDA}$) on over $\mathbf{14}$ $\mathbf{million}$ $\mathbf{rows}$ of advertising data to validate ad performance metrics and uncover platform-specific behavior.Quantitative Analysis: Performed rigorous $\mathbf{hypothesis}$ $\mathbf{testing}$ using $\mathbf{ANOVA}$ and $\mathbf{Levene's}$ $\mathbf{Test}$, establishing a $\mathbf{statistically}$ $\mathbf{significant}$ difference in both the mean and $\mathbf{volatility}$ of $\mathbf{ROI}$ ($\mathbf{Spend}$ $\mathbf{Per}$ $\mathbf{Impression}$) between YouTube and social media publishers1111.Technical Discovery: Discovered that key ad factors like $\mathbf{video}$ $\mathbf{position}$ and $\mathbf{advertiser}$ $\mathbf{category}$ had a $\mathbf{medium}$ $\mathbf{effect}$ on estimated $\mathbf{Cost}$ $\mathbf{Per}$ $\mathbf{Impression}$ ($\mathbf{CPI}$) but a $\mathbf{small}$ $\mathbf{effect}$ on raw Impressions, suggesting these factors are primarily used in the underlying platform's $\mathbf{CPM}$ $\mathbf{estimation}$ models222222222.Agile Iteration: Demonstrated an agile approach by starting with a small $\mathbf{one}$-$\mathbf{day}$ dataset, defining hypotheses, and then scaling the analysis to $\mathbf{seven}$ $\mathbf{days}$ of data ($\mathbf{14}$ $\mathbf{million}$ $\mathbf{rows}$) based on initial findings and peer feedback, confirming the stability of key results3333333333333333.Technologies Utilized$\mathbf{Python}$ ($\mathbf{Pandas}$, $\mathbf{NumPy}$, $\mathbf{Matplotlib}$, $\mathbf{Seaborn}$, $\mathbf{Streamlit}$), $\mathbf{SQL}$, $\mathbf{OpenAI}$ ($\mathbf{GPT}$-$5$-$\mathbf{Mini}$), $\mathbf{Whisper}$ (Audio Transcription), $\mathbf{FFmpeg}$ (Media Processing), $\mathbf{Statistical}$ $\mathbf{Testing}$ ($\mathbf{SciPy}$).
"""
cv_text = """Cheyenne Hawkings

Mathematician & Statistician
📍 Claremont, Cape Town, South Africa
📧 cheyennejasmine@gmail.com
 | 📞 +27 63 882 1413
Eligible to work in the UK from 2026

Key Skills

Basic proficiency in Python, R, SQL, and Java

Proficient in Microsoft Word and Excel

Strong analytical, tutoring, and administrative skills

Experienced in portfolio management and data science applications

Professional Experience

Terra Firma – Portfolio Manager
Oct 2023 – Present

Manages select client portfolios

Expanded role to include data science responsibilities

Chit Chat Tutoring – Tutor & Account Manager
Jan 2021 – Feb 2023, Cape Town

Tutored Mathematics, Physics, English, and Biology

Managed client relations, invoicing, bookkeeping, and debt collection

Master Maths – Tutor & Administrator
Jan 2020 – Dec 2020, Cape Town

Tutored Mathematics and Physical Science (IEB matric level)

Oversaw student timetables and administrative tasks

Elite Tutors – Tutor
Jun 2018 – Nov 2019, Cape Town

Tutored Mathematics, English, and Physics

Assisted in planning and facilitating group workshops

Education

UNISA – BSc Mathematics and Statistics
Jan 2021 – Present

Transferred credits from UCT

University of Cape Town – Actuarial Science
Feb 2015 – Dec 2018

Completed first two years of study

Durban Girls’ High School – Matric Certificate
2010 – 2014

Achieved 7 distinctions and an aggregate of 89.9%

Achievements

Targeting Talent Programme (Wits University, 2012–2014): Selected for excellence in Mathematics & Science

National Benchmark Tests (2014): 90% Mathematics, 83% Academic Literacy, 83% Quantitative Literacy

Douglas Livingstone Writing Competition (2014): 2nd place, Creative Writing Essay

Toastmasters Leadership Programme (2013): 2nd place, Prepared Speech

Chairperson of S.M.I.L.E (2013): Led English teaching initiative for underprivileged children

References

Shaun Diamond – Head of O&M | 📞 +27 82 466 1811

Hannelie – Former Branch Manager, Master Maths | 📞 +27 82 076 4644 """

# Read CSV of (company_name, job_posting)
df = pd.read_csv('/Users/cheyennehawkings/Documents/jobs.csv')

openai.api_key = os.getenv("my_api_key")  # or put your key here directly

def generate_cover_letter(company, title, listing_text):
    prompt = f"""
Write a highly tailored, accomplishment-focused cover letter for Cheyenne Hawkings, referencing her advanced skills and project experience as detailed below, applying to a top {title} position at {company}.
She has full right to work in the UK.
Job Posting:
{listing_text}

Job Title: 
{title}

Relevant experience from recent internship:
{system_message}

Context from CV:
{cv_text}

The letter should reference relevant technical skills, project impact, workflow automation contributions, leadership, and client/stakeholder communication as relevant to the {listing_text}.More importantly, it should have a sincere tone and mention that I have 2 courses remaining to complete my Bsc Maths and Statistics degree, I have completed it while working to fun it and as a result I have been able to gain a lot of different experience over the last few years and I am highly adaptable. It should not read as generic or AI-generated.
"""
    response = openai.chat.completions.create(
        model="gpt-4",  # or "gpt-3.5-turbo" if you don't have access to gpt-4
        messages=[
            {"role": "system", "content": system_message},
            {"role": "user", "content": prompt}
        ],
        max_tokens=500,
        temperature=0.6
    )
    return response.choices[0].message.content.strip()

results = []
for _, row in tqdm(df.iterrows(), total=len(df)):
    company = row['company_name']
    title = row['title']
    listing_text = row['listing_text']
    letter = generate_cover_letter(company, title, listing_text)
    results.append({"company_name": company, "listing_text": listing_text, "cover_letter": letter})

results_df = pd.DataFrame(results)
results_df.to_csv('cheyenne_cover_letters.csv', index=False)