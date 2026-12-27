# DocuFlow India — System Architecture

## High-Level Pipeline

```mermaid
flowchart TD
    A["Document Upload (PDF / PNG / JPG)"] --> B["Content-Based Ingestion\n(Magic bytes, <=10 MB, <=5 pages, UUID filename)"]
    B --> C["Page Renderer\n(pypdfium2, EXIF normalise, RGB, <=2048px)"]
    C --> D["BharatGen Patram 1.5 7B\n(TransformersReader / VLLMReader)\nprompts/extract_invoice_v1.txt"]
    D --> E{"Strict JSON Parser"}
    E -- "Invalid JSON" --> F["Single Repair Pass\nprompts/repair_json_v1.txt"]
    F -- "Still Invalid" --> G["EXTRACTION_FAILED\n(Human Review Queue)"]
    E -- "Valid JSON" --> H["Deterministic Normaliser\n(INR commas, dates, GSTIN, ABSTAIN audit)"]
    F -- "Valid JSON" --> H
    H --> I["Deterministic Validation Engine\n(Rules R1–R13, ₹0.01 tolerance)"]
    PO[("SQLite PO Database\n& Approved Invoices")] --> I
    I --> J{"Zero Failures,\nZero ABSTAIN,\nZero Parse Warnings?"}
    J -- "Yes" --> K["AUTO_APPROVED"]
    J -- "No" --> L["NEEDS_REVIEW\n(Plain-English Explanations)"]
    L --> M["Human Reviewer\n(Edit, Approve / Reject, Audit Log)"]
    K --> N["Structured Export (CSV / JSON)"]
    M --> N
```

## Core Separation of Concerns

| Layer | Responsibility | Key Principle |
| :--- | :--- | :--- |
| **Perception (`docuflow/models/patram_client.py`)** | Reads invoice images and outputs structured JSON + `ABSTAIN` signals via `bharatgenai/Patram1.5-7B`. | Never performs arithmetic, PO comparison, or approval decisions. |
| **Normalisation (`docuflow/normalise/normaliser.py`)** | Parses Indian number formatting (`1,23,456.00`), dates, currencies, and GSTINs. | Preserves raw values inside `audit_changes` and never guesses `ABSTAIN`. |
| **Verification (`docuflow/validation/rules.py`)** | Runs pure Python rules `R1–R13` including mod-36 GSTIN check digit and line-level PO matching. | Tolerance `₹0.01`; returns `PASS / FAIL / SKIPPED` + plain-English explanation. |
| **Persistence (`docuflow/storage/`)** | SQLAlchemy + SQLite storage for documents, POs, reviews, and privacy-safe audit logs. | Audit logs record document IDs and rule outcomes only — never invoice contents. |
| **API (`docuflow/api/main.py`)** | FastAPI REST service for upload, retrieval, review, PO CRUD, exports, and evaluation status. | Content-based upload guard, random filenames, no filesystem paths leaked. |
| **UI (`docuflow/ui/app.py`)** | 10-page Streamlit enterprise dashboard for operations and human-in-the-loop review. | Displays real measured evaluation artifacts only. |

## Validation Rules (R1–R13)

- **R1:** `quantity × unit_price ≈ taxable_value` per line item.
- **R2:** `taxable_value × tax_rate_percent/100 ≈ tax_amount` per line item.
- **R3:** `sum(line taxable values) ≈ subtotal`.
- **R4:** `CGST + SGST` (or `IGST`, never both) `≈ sum(line tax amounts)`.
- **R5:** `subtotal + total_tax ≈ invoice total`.
- **R6:** Every line item GST rate belongs to `config/gst.yaml`.
- **R7:** Invoice date parses, is not in the future, and is on/after `2017-07-01`.
- **R8:** GSTIN format (15 chars, state code `01–37`, mod-36 check character).
- **R9:** Duplicate detection (`supplier_gstin + invoice_number` against already-approved invoices).
- **R10:** Referenced purchase order exists in SQLite PO database.
- **R11:** Invoice descriptions, quantities, unit prices, taxable values, taxes, and grand total match PO within `₹0.01`.
- **R12:** Invoice supplier GSTIN matches PO supplier GSTIN.
- **R13:** Required fields present and not abstained (`invoice_number`, `invoice_date`, `supplier.name`, `total`).
