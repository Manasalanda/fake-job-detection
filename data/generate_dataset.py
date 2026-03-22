"""
╔══════════════════════════════════════════════════════════════╗
║   FAKE JOB POST DETECTION — PART 2 of 6                     ║
║   File: data/generate_dataset.py                            ║
║   Purpose: Generate synthetic training dataset              ║
╚══════════════════════════════════════════════════════════════╝

WHY THIS FILE EXISTS:
  The real dataset (EMSCAD) is from Kaggle. Since we may not always
  have internet access, this file generates a realistic synthetic
  dataset with the SAME 17-column structure.

REAL DATASET:
  Download from: https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction
  File name    : fake_job_postings.csv
  Just drop it in the data/ folder — no other change needed.

HOW TO RUN:
  python3 data/generate_dataset.py

OUTPUT:
  data/fake_job_postings.csv  — 5,000 rows, 17 columns
  Class distribution: ~4500 Real (90%) + 500 Fake (10%)
  Matches real-world EMSCAD imbalance ratio of ~17:1 (we use 9:1 here)
"""

import pandas as pd
import numpy  as np
import random
import os

random.seed(42)
np.random.seed(42)


# ══════════════════════════════════════════════════════════════
# VOCABULARY BANKS
# ══════════════════════════════════════════════════════════════

# ── Real job titles ───────────────────────────────────────────
REAL_TITLES = [
    "Software Engineer", "Senior Software Engineer", "Data Analyst",
    "Data Scientist", "Product Manager", "Marketing Specialist",
    "Business Analyst", "Frontend Developer", "Backend Developer",
    "Full Stack Developer", "DevOps Engineer", "UX Designer",
    "Content Writer", "Sales Manager", "HR Generalist",
    "Financial Analyst", "Operations Manager", "Customer Support Specialist",
    "Machine Learning Engineer", "Cloud Architect", "Cybersecurity Analyst",
    "Project Manager", "Graphic Designer", "Quality Assurance Engineer",
    "Technical Writer", "Database Administrator", "Network Engineer",
    "iOS Developer", "Android Developer", "Data Engineer",
]

# ── Fake job titles ───────────────────────────────────────────
FAKE_TITLES = [
    "Work From Home - Earn ₹50,000/Month",
    "Data Entry Specialist - Urgent Hiring - No Experience",
    "Online Typing Job - Start Earning Today",
    "Part Time Work From Home - Earn Daily",
    "Easy Online Job - Immediate Joining - No Interview",
    "Make Money From Home - Flexible Hours - Unlimited Earning",
    "Survey Taker - Earn Extra Income Daily",
    "Virtual Assistant - Earn ₹800 Per Hour",
    "Home Based Business Opportunity - Guaranteed Income",
    "Freelance Work - Weekly Payments - No Boss",
    "Urgently Required 500 Candidates - Immediate Placement",
    "Hot Vacancy - Earn ₹10,000 Per Day - Apply Now",
    "No Degree Required - Huge Salary - Work From Home",
    "Guaranteed Job Placement - 100% Hiring",
    "Simple Copy Paste Work - Earn Without Investment",
]

# ── Real companies ────────────────────────────────────────────
REAL_COMPANIES = [
    "Infosys", "Wipro", "TCS", "Cognizant", "HCL Technologies",
    "Accenture India", "IBM India", "Oracle India", "Microsoft India",
    "Amazon India", "Flipkart", "Zomato", "Paytm", "Ola Cabs",
    "Byju's", "Swiggy", "Razorpay", "Freshworks", "Zerodha", "PhonePe",
]

FAKE_COMPANIES = [
    "Global Opportunities Ltd", "QuickHire Solutions", "FastCash Enterprises",
    "HomeBiz Inc", "EasyMoney Corp", "WorkNow Agency", "TopPay Ltd",
    "MegaEarnings Co", "Profit365 Solutions", "WeHireAll",
]

# ── Real description sentences ────────────────────────────────
REAL_DESC = [
    "We are looking for a highly motivated professional to join our growing team.",
    "The ideal candidate will have strong communication and analytical skills.",
    "You will be responsible for managing projects and collaborating with cross-functional stakeholders.",
    "Experience with modern software development practices is required.",
    "We offer a competitive salary, health insurance, and excellent growth opportunities.",
    "Must have strong problem-solving skills and keen attention to detail.",
    "You will work in an agile environment with daily standups and bi-weekly sprints.",
    "The candidate should be comfortable working independently and within a team.",
    "This position requires 2-5 years of relevant industry experience.",
    "We value diversity, inclusion, and innovation in everything we do.",
    "Proficiency in relevant tools and technologies is expected from day one.",
    "The role involves close collaboration with product, design, and engineering teams.",
    "Candidates should have excellent interpersonal and presentation skills.",
    "You will report directly to the Head of Engineering / Director.",
    "Performance bonuses and promotion opportunities are available based on merit.",
    "Our offices are located in Bangalore, Mumbai, and Hyderabad.",
    "We follow an open-door policy and encourage knowledge sharing.",
    "The company provides 21 days of paid leave and flexible work arrangements.",
    "Mentorship programmes and learning budgets are provided to all employees.",
    "Background verification and reference checks will be conducted.",
]

REAL_REQUIREMENTS = [
    "Bachelor's degree in Computer Science, Engineering, or a related field.",
    "2+ years of professional experience in a similar role.",
    "Strong proficiency in Python, Java, or C++.",
    "Experience with SQL databases and data warehousing concepts.",
    "Knowledge of cloud platforms such as AWS, Azure, or GCP.",
    "Excellent written and verbal communication skills in English.",
    "Ability to work independently and as part of a collaborative team.",
    "Familiarity with Agile and Scrum methodologies.",
    "Strong analytical and quantitative reasoning skills.",
    "A portfolio or GitHub profile showcasing previous work is a plus.",
    "Experience with React, Node.js, or similar modern frameworks.",
    "Understanding of CI/CD pipelines and DevOps best practices.",
    "Willingness to travel occasionally for client meetings.",
    "Master's degree or relevant certification is preferred.",
]

REAL_BENEFITS = [
    "Comprehensive health insurance (self + family) and dental coverage.",
    "Provident fund, gratuity, and performance-based annual bonus.",
    "21 days paid leave + 10 public holidays per year.",
    "Work-from-home flexibility 2 days per week.",
    "Annual learning budget of ₹25,000 for courses and certifications.",
    "Company-sponsored team outings and annual retreats.",
    "Stock options / ESOPs for senior roles.",
    "Free lunch and snacks at the office.",
    "Cab reimbursement or company shuttle service.",
    "Parental leave: 6 months maternity, 2 weeks paternity.",
]

# ── Fake description sentences ────────────────────────────────
FAKE_DESC = [
    "URGENT HIRING!!! Apply immediately and start earning TODAY!",
    "No experience required! We train you for FREE in just 2 days!",
    "Earn up to ₹50,000 per month working from the comfort of your home!",
    "LIMITED SLOTS AVAILABLE — don't miss this once-in-a-lifetime opportunity!",
    "Our company GUARANTEES 100% job placement and on-time salary every day!",
    "Be your own boss and work whenever you want, wherever you want!",
    "Pay a small refundable registration fee of ₹999 to secure your position.",
    "We are hiring 1000 candidates IMMEDIATELY — no interview, no waiting!",
    "Earn money by clicking, typing, and completing simple online tasks!",
    "All you need is a smartphone and internet connection to earn big!",
    "Refer your friends and earn ₹500 bonus commission for every joining!",
    "Salary transferred directly to your bank account EVERY DAY!",
    "NO DEGREE REQUIRED — we just need hardworking individuals willing to earn!",
    "Contact our HR representative on WhatsApp for INSTANT joining letter!",
    "This opportunity is only available for the next 24 HOURS — act fast!",
    "We have already paid ₹5 crore to 10,000+ happy employees last month!",
    "Work only 2-3 hours per day and earn a full-time salary — guaranteed!",
]

FAKE_REQUIREMENTS = [
    "No prior experience necessary — absolutely anyone can do this job.",
    "Must have a bank account to receive daily payments.",
    "Only a smartphone with internet connection is required.",
    "Pay a small refundable security deposit of ₹999 to start immediately.",
    "Must be 18 years or older with valid Aadhaar card.",
    "Training provided — you can start earning on the very same day!",
    "Willing to work flexible hours (no fixed schedule required).",
    "Must keep all job details strictly confidential.",
    "No background check or interview required — joining is instant.",
    "Must be able to refer at least 2 friends to qualify for bonus.",
]

FAKE_BENEFITS = [
    "Unlimited earning potential with no cap on daily income.",
    "Work from home — no commute, no dress code, no boss.",
    "Daily payments directly to your bank account without delays.",
    "Earn ₹500 bonus for every friend you refer successfully.",
    "Free training, free materials — zero investment required.",
    "Flexible schedule — work 2 hours or 10 hours, your choice.",
]

# ── Categorical values ────────────────────────────────────────
EMPLOYMENT_TYPES  = ["Full-time", "Part-time", "Contract", "Temporary", "Other"]
EXPERIENCE_LEVELS = ["Not Applicable", "Internship", "Entry level",
                     "Associate", "Mid-Senior level", "Director", "Executive"]
EDUCATION_LEVELS  = ["Unspecified", "High School or equivalent", "Some College",
                     "Bachelor's Degree", "Master's Degree", "Doctorate"]
LOCATIONS = [
    "Bangalore, Karnataka", "Mumbai, Maharashtra", "Delhi, NCR",
    "Hyderabad, Telangana", "Chennai, Tamil Nadu", "Pune, Maharashtra",
    "Kolkata, West Bengal", "Ahmedabad, Gujarat", "Jaipur, Rajasthan",
    "Noida, Uttar Pradesh", "Gurgaon, Haryana", "Remote",
]


def _sample(pool, n):
    """Pick n items from pool without replacement (safe if n > len)."""
    return random.sample(pool, min(n, len(pool)))


def _make_text(pool, n):
    """Join n randomly sampled sentences from pool."""
    return " ".join(_sample(pool, n))


# ══════════════════════════════════════════════════════════════
# RECORD GENERATORS
# ══════════════════════════════════════════════════════════════

def _real_record():
    company = random.choice(REAL_COMPANIES)
    return {
        "title"              : random.choice(REAL_TITLES),
        "location"           : random.choice(LOCATIONS),
        "department"         : random.choice(["Engineering", "Marketing", "Finance",
                                               "HR", "Operations", "Design", ""]),
        "salary_range"       : "",  # real posts often omit salary range
        "company_profile"    : (
            f"{company} is a leading organization with over "
            f"{random.randint(5, 30)} years of industry experience, "
            f"serving clients across {random.randint(10,50)} countries "
            f"with a workforce of {random.randint(500,200000):,} employees."
        ),
        "description"        : _make_text(REAL_DESC,         n=random.randint(4, 7)),
        "requirements"       : _make_text(REAL_REQUIREMENTS,  n=random.randint(3, 5)),
        "benefits"           : _make_text(REAL_BENEFITS,      n=random.randint(2, 4)),
        "telecommuting"      : random.choice([0, 0, 0, 1]),         # mostly office
        "has_company_logo"   : random.choice([1, 1, 1, 0]),         # mostly have logo
        "has_questions"      : random.choice([0, 0, 1]),
        "employment_type"    : random.choice(EMPLOYMENT_TYPES[:-1]),
        "required_experience": random.choice(EXPERIENCE_LEVELS[2:]),
        "required_education" : random.choice(EDUCATION_LEVELS[3:]),
        "industry"           : random.choice(["Information Technology",
                                               "Financial Services", "E-Commerce",
                                               "Healthcare", "Retail", ""]),
        "function"           : random.choice(["Engineering", "Sales", "Marketing",
                                               "Finance", "Operations", ""]),
        "fraudulent"         : 0,
    }


def _fake_record():
    return {
        "title"              : random.choice(FAKE_TITLES),
        "location"           : random.choice(LOCATIONS + ["Online", "Anywhere"]),
        "department"         : "",
        "salary_range"       : random.choice([
            "₹50,000/month", "₹800/hour", "₹10,000/day",
            "$5000/month", "Unlimited earnings", "₹5 lakh/month"
        ]),
        "company_profile"    : random.choice([
            "",  # ← fake posts very often have NO company profile
            "",
            "",
            f"{random.choice(FAKE_COMPANIES)} — helping people earn from home since 2020.",
        ]),
        "description"        : _make_text(FAKE_DESC,         n=random.randint(3, 6)),
        "requirements"       : _make_text(FAKE_REQUIREMENTS,  n=random.randint(2, 4)),
        "benefits"           : _make_text(FAKE_BENEFITS,      n=random.randint(2, 3)),
        "telecommuting"      : 1,                                    # always remote
        "has_company_logo"   : random.choice([0, 0, 0, 1]),         # usually no logo
        "has_questions"      : 0,                                    # no screening
        "employment_type"    : random.choice(["Part-time", "Contract", "Other"]),
        "required_experience": random.choice(["Not Applicable", "Internship"]),
        "required_education" : random.choice(["Unspecified", "High School or equivalent"]),
        "industry"           : "",
        "function"           : "",
        "fraudulent"         : 1,
    }


# ══════════════════════════════════════════════════════════════
# MAIN GENERATOR FUNCTION
# ══════════════════════════════════════════════════════════════
def generate_dataset(
    n_real: int  = 4500,
    n_fake: int  = 500,
    save_path: str = "data/fake_job_postings.csv"
) -> pd.DataFrame:
    """
    Generate and save the synthetic dataset.

    Parameters:
        n_real    : number of real (legitimate) job records
        n_fake    : number of fake (fraudulent) job records
        save_path : output CSV path

    Returns:
        pd.DataFrame with all records shuffled
    """
    print(f"Generating {n_real} real + {n_fake} fake records ...")
    records = (
        [_real_record() for _ in range(n_real)] +
        [_fake_record() for _ in range(n_fake)]
    )

    df = (
        pd.DataFrame(records)
          .sample(frac=1, random_state=42)      # shuffle
          .reset_index(drop=True)
    )

    os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else ".", exist_ok=True)
    df.to_csv(save_path, index=False)

    print(f"Dataset saved → {save_path}")
    print(f"Shape        : {df.shape}")
    print(f"Columns      : {list(df.columns)}")
    print(f"\nClass distribution:")
    print(df["fraudulent"].value_counts().rename({0: "Real", 1: "Fake"}).to_string())
    print(f"\nImbalance ratio: {n_real}:{n_fake}  ({n_real/n_fake:.1f}:1)")
    return df


# ══════════════════════════════════════════════════════════════
# ENTRY POINT
# ══════════════════════════════════════════════════════════════
if __name__ == "__main__":
    import sys
    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    path = os.path.join(base, "data", "fake_job_postings.csv")
    generate_dataset(n_real=4500, n_fake=500, save_path=path)
    