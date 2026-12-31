"""Generates the fictional demo handbook."""
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate

PAGES = [
    ("Leave Policy", ["Full-time employees receive 24 days of paid annual leave per calendar year.",
        "Up to 6 unused days can be carried forward and must be used by 31 March.",
        "Sick leave is 10 days per year. A medical certificate is required after 3 consecutive days."]),
    ("Remote Work", ["Employees may work remotely up to 3 days per week with manager approval.",
        "New joiners must work from the office for their first 60 days.",
        "A one-time home office allowance of INR 15,000 is provided."]),
    ("Information Security", ["Passwords must be at least 14 characters and multi-factor authentication is mandatory.",
        "A lost or stolen laptop must be reported to IT Security within 2 hours.",
        "Company data must never be copied to personal USB drives."]),
    ("Expenses and Travel", ["Expense claims must be submitted within 30 days with receipts.",
        "The daily meal limit during business travel is INR 1,200.",
        "Form EXP-7 is required for any claim above INR 50,000."]),
    ("Performance and Exit", ["Performance reviews take place every April and October.",
        "The notice period is 60 days for confirmed employees and 15 days during probation."]),
]

styles = getSampleStyleSheet()
story = []
for title, lines in PAGES:
    story.append(Paragraph(title, styles["Heading1"]))
    story += [Paragraph(line, styles["BodyText"]) for line in lines]
    story.append(PageBreak())
SimpleDocTemplate("data/sample/acme_handbook.pdf", title="Acme Handbook (fictional)").build(story[:-1])
