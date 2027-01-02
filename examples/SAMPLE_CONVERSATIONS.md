# Example Conversations — DMS AI-Powered Medical Chatbot (`NileCare Medical Group`)

These examples illustrate real end-to-end interactions matching the exact REST API contracts, response headers (`X-Response-Type`, `X-Intent`, `X-Language`), and strict separation between conversational medical text (`{"answer": "..."}`) and structured action payloads.

---

## Example 1 — Multi-Turn Medical Triage (Arabic) -> Geospatial Nearest Branch -> Booking Validation Gate -> Verified Booking

### Turn 1 — Symptom Description + Neighborhood (`medical_question`)
**Request:** `POST /api/v1/chat`
```json
{
  "session_id": "demo_sess_pediatrics_ar",
  "message": "السلام عليكم، أخويا الصغير عنده 6 سنين وعنده إسهال وبيرجع من إمبارح، إحنا حالياً عند رمسيس، أعمل إيه وأروح فين؟"
}
```
**Response Headers:** `X-Response-Type: text` | `X-Intent: medical_question` | `X-Language: ar`
```json
{
  "answer": "وعليكم السلام، أتفهم قلقك على أخيك الصغير. الإسهال والقيء المتكرر عند الأطفال يستدعيان مراقبة علامات الجفاف عن كثب.\n\nتقييم الخطورة: توجه إلى أقرب قسم طوارئ فوراً إذا ظهرت علامات جفاف شديد (عدم وجود دموع، جفاف الفم، قلة التبول) أو خمول شديد أو تشنجات.\n\nنصائح آمنة: قدّم له محلول الجفاف الفموي وسوائل بكميات صغيرة ومتكررة، وتجنّب إعطاء أي أدوية دون استشارة طبية.\n\nالتخصص الأنسب: عيادة طب الأطفال. وبما أنك بالقرب من رمسيس، فإن أقرب فرع لك هو فرع القاهرة (د. ياسمين عادل — طب الأطفال). هل ترغب في حجز موعد مع د. ياسمين عادل في فرع القاهرة؟"
}
```

### Turn 2 — Evaluative Follow-Up (`Clarify-Before-Execute`)
**Request:** `POST /api/v1/chat`
```json
{
  "session_id": "demo_sess_pediatrics_ar",
  "message": "معلش مين تاني غير د. ياسمين في طب الأطفال وأماكنهم فين؟"
}
```
**Response Headers:** `X-Response-Type: text` | `X-Intent: greeting_or_other` | `X-Language: ar`
```json
{
  "answer": "بناءً على موقعك في رمسيس، اقترحتُ د. ياسمين عادل لأنها في فرع القاهرة الأقرب إليك. أطباء طب الأطفال الآخرون في فروعنا هم:\n- د. نورهان سامي (أخصائي طب الأطفال) في فرع الإسكندرية.\n- د. نورة الشهري (استشاري طب الأطفال) في فرع الرياض.\nهل تود استكمال بيانات حجز الموعد مع د. ياسمين عادل في فرع القاهرة؟"
}
```

### Turn 3 — Booking Request Without Patient Details -> Validation Gate Blocks Empty Booking
**Request:** `POST /api/v1/chat`
```json
{
  "session_id": "demo_sess_pediatrics_ar",
  "message": "الدكاترة دي بعيدة، خلاص احجزلي مع د. ياسمين عادل"
}
```
**Response Headers:** `X-Response-Type: action` | `X-Intent: book_appointment` | `X-Language: ar`
```json
{
  "action": "book_appointment",
  "status": "needs_clarification",
  "missing_fields": ["preferred_day", "patient_name", "patient_phone", "visit_type"],
  "resolved_slots": {
    "doctor_name": "د. ياسمين عادل",
    "doctor_id": 8,
    "specialty": "طب الأطفال",
    "specialty_id": 6,
    "branch": "القاهرة",
    "branch_id": 1,
    "hospital": "مجموعة نايل كير الطبية - فرع القاهرة",
    "hospital_id": 1,
    "available_days": ["Sunday", "Monday", "Wednesday"],
    "patient_name": null,
    "patient_phone": null,
    "patient_age": null,
    "patient_location": "رمسيس، القاهرة",
    "visit_type": null,
    "preferred_day": null,
    "preferred_date": null
  },
  "candidates": {
    "branches": [],
    "specializations": [],
    "doctors": []
  }
}
```

### Turn 4 — Completing Mandatory Intake Fields -> Verified Booking JSON
**Request:** `POST /api/v1/chat`
```json
{
  "session_id": "demo_sess_pediatrics_ar",
  "message": "احجز لي موعد مع د. ياسمين عادل في فرع القاهرة يوم الأحد 2027-01-10، الاسم: محمود كمال، الهاتف: 01060201151، السن: 6، المنطقة: رمسيس، القاهرة، كشف جديد"
}
```
**Response Headers:** `X-Response-Type: action` | `X-Intent: book_appointment` | `X-Language: ar`
```json
{
  "action": "book_appointment",
  "status": "verified",
  "booking_reference": "NILE-270102-0137",
  "doctor_name": "د. ياسمين عادل",
  "doctor_id": 8,
  "specialty": "طب الأطفال",
  "specialty_id": 6,
  "branch": "القاهرة",
  "branch_id": 1,
  "hospital": "مجموعة نايل كير الطبية - فرع القاهرة",
  "hospital_id": 1,
  "patient_name": "محمود كمال",
  "patient_phone": "01060201151",
  "patient_age": 6,
  "patient_location": "رمسيس، القاهرة",
  "visit_type": "first_visit",
  "preferred_day": "Sunday",
  "preferred_date": "2027-01-10",
  "branch_address": "42 شارع عباس العقاد، مدينة نصر، القاهرة",
  "branch_phone": "+20 10 2483 9104"
}
```

---

## Example 1B — Multi-Turn Medical Triage (English) -> Booking Suggestion -> Verified Booking

### Turn 1 — Symptom Assessment (`medical_question`)
**Request:** `POST /api/v1/chat`
```json
{
  "session_id": "demo_sess_neuro_en",
  "message": "I've been having a severe headache and fever for two days, what should I do?"
}
```
**Response Headers:** `X-Response-Type: text` | `X-Intent: medical_question` | `X-Language: en`
```json
{
  "answer": "I'm sorry you're dealing with a severe headache and fever for two days. Please rest in a quiet, dim room, stay hydrated, and monitor your temperature. Seek immediate emergency care (123 in Egypt / 997 in Saudi Arabia) if you notice a stiff neck, confusion, sudden weakness, or vision changes. Because symptoms have lasted over 24 hours, we recommend seeing a Neurology or Internal Medicine specialist. Which city or branch are you closest to so we can help you book an appointment at NileCare Medical Group?"
}
```

### Turn 2 — Verified Booking with Mandatory Patient Details (`book_appointment`)
**Request:** `POST /api/v1/chat`
```json
{
  "session_id": "demo_sess_neuro_en",
  "message": "Book with Dr. Sarah Hassan in Neurology at the Cairo branch on Sunday 2027-01-10, Patient Name: Sara Ali, Phone: 01012345678, First Visit"
}
```
**Response Headers:** `X-Response-Type: action` | `X-Intent: book_appointment` | `X-Language: en`
```json
{
  "action": "book_appointment",
  "status": "verified",
  "booking_reference": "NILE-270102-0138",
  "doctor_name": "Dr. Sarah Hassan",
  "doctor_id": 1,
  "specialty": "Neurology",
  "specialty_id": 2,
  "branch": "Cairo",
  "branch_id": 1,
  "hospital": "NileCare Medical Group - Cairo Branch",
  "hospital_id": 1,
  "patient_name": "Sara Ali",
  "patient_phone": "01012345678",
  "visit_type": "first_visit",
  "preferred_day": "Sunday",
  "preferred_date": "2027-01-10",
  "branch_address": "42 Abbas El-Akkad St., Nasr City, Cairo",
  "branch_phone": "+20 10 2483 9104"
}
```

---

## Example 2 — Hospital Directory Lookups (Doctors, Specializations & Geospatial Nearest Branch)

### 2A — Listing Cardiologists at the Riyadh Branch (English)
**Request:** `POST /api/v1/chat`
```json
{
  "session_id": "demo_sess_lookup_en",
  "message": "Who are the cardiologists at the Riyadh branch?"
}
```
**Response Headers:** `X-Response-Type: action` | `X-Intent: list_doctors` | `X-Language: en`
```json
{
  "action": "list_doctors",
  "specialty": "Cardiology",
  "specialty_id": 1,
  "branch": "Riyadh",
  "branch_id": 4,
  "doctors": [
    {
      "doctor_id": 22,
      "code": "doc_khalid_almansouri",
      "name": "Dr. Khalid Al-Mansouri",
      "specialty": "Cardiology",
      "branch": "Riyadh",
      "available_days": ["Sunday", "Tuesday", "Thursday"]
    },
    {
      "doctor_id": 23,
      "code": "doc_layla_nasser",
      "name": "Dr. Layla Nasser",
      "specialty": "Cardiology",
      "branch": "Riyadh",
      "available_days": ["Saturday", "Monday", "Wednesday"]
    }
  ]
}
```

### 2B — Listing Specializations at the Alexandria Branch (English)
**Request:** `POST /api/v1/chat`
```json
{
  "session_id": "demo_sess_lookup_en",
  "message": "What specializations are available at the Alexandria branch?"
}
```
**Response Headers:** `X-Response-Type: action` | `X-Intent: list_specializations` | `X-Language: en`
```json
{
  "action": "list_specializations",
  "branch": "Alexandria",
  "branch_id": 2,
  "hospital": "NileCare Medical Group",
  "specializations": [
    "Cardiology",
    "Neurology",
    "Orthopedics",
    "Dermatology",
    "Internal Medicine",
    "Pediatrics"
  ]
}
```

### 2C — Geospatial Nearest Branch for an Unlisted City (`Al-Baha, Saudi Arabia`)
**Request:** `POST /api/v1/chat`
```json
{
  "session_id": "demo_sess_geo_ar",
  "message": "أنا في الباحة إيه أقرب فرع ليا؟"
}
```
**Response Headers:** `X-Response-Type: action` | `X-Intent: list_branches` | `X-Language: ar`
```json
{
  "action": "list_branches",
  "status": "nearest_branches_found",
  "hospital": "مجموعة نايل كير الطبية",
  "hospital_id": 1,
  "requested_location": "الباحة",
  "branches": [
    {
      "branch_id": 5,
      "code": "jeddah",
      "name": "جدة",
      "city": "جدة",
      "country": "المملكة العربية السعودية",
      "address": "شارع التحلية، حي الروضة، جدة",
      "phone": "+966 50 714 8239",
      "distance_km": 295.4
    },
    {
      "branch_id": 4,
      "code": "riyadh",
      "name": "الرياض",
      "city": "الرياض",
      "country": "المملكة العربية السعودية",
      "address": "طريق الملك فهد، حي العليا، الرياض",
      "phone": "+966 55 482 9103",
      "distance_km": 745.1
    }
  ]
}
```

---

## Example 3 — Voice Input Transcription & End-to-End Processing

### 3A — Pure Transcription Endpoint (`POST /api/v1/voice/transcribe`)
**Request:** `multipart/form-data` (`file=@chest_pain_ar.mp3`)
```json
{
  "text_transcribed": "عندي ألم في الصدر من الصبح وبحس بضيق في التنفس كده",
  "language": "ar",
  "language_probability": 0.99,
  "duration_seconds": 5.4,
  "model": "nova-3",
  "device": "cloud",
  "compute_type": "api"
}
```

### 3B — End-to-End Voice Chat (`POST /api/v1/chat/voice` — Arabic Red-Flag Emergency Escalation)
**Request:** `multipart/form-data` (`file=@chest_pain_ar.mp3`, `session_id=demo_voice_ar`)

**Response Headers:** `X-Session-ID: demo_voice_ar` | `X-Response-Type: text` | `X-Intent: medical_question` | `X-Language: ar` | `X-Emergency: true`
```json
{
  "text_transcribed": "عندي ألم في الصدر من الصبح وبحس بضيق في التنفس كده",
  "detected_language": "ar",
  "language_probability": 0.99,
  "duration_seconds": 5.4,
  "chat_response": {
    "answer": "تنبيه طوارئ عاجل: الأعراض التي ذكرتها (ألم في الصدر مع ضيق في التنفس) قد تشير إلى حالة طارئة تستدعي تدخلاً فورياً. يرجى التوجه فوراً إلى أقرب قسم طوارئ أو الاتصال بالإسعاف (123 في مصر / 997 في السعودية) دون تأخير.\n\nبعد الاطمئنان الطبي العاجل، يسعدنا مساعدتك في حجز موعد متابعة في عيادة أمراض القلب والأوعية الدموية أو الصدر والجهاز التنفسي بأقرب فرع لمجموعة نايل كير الطبية."
  }
}
```
