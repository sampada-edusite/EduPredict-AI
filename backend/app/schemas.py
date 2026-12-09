"""Pydantic request models (validation mirrors ml/schema.py)."""
from __future__ import annotations

import re
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator

ExtraLevel = Literal["No Activity", "Low", "Moderate", "High"]
IncomeCat = Literal["Low", "Middle", "High"]
ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_\-./]{0,39}$")


class StudentFeatures(BaseModel):
    model_config = ConfigDict(extra="forbid")

    study_hours_per_week: Optional[float] = Field(None, ge=0, le=80, description="Hours of self-study per week")
    attendance_pct: Optional[float] = Field(None, ge=0, le=100)
    previous_marks: Optional[float] = Field(None, ge=0, le=100)
    assignments_completed_pct: Optional[float] = Field(None, ge=0, le=100)
    sleep_hours_per_day: Optional[float] = Field(None, ge=0, le=24)
    extracurricular_level: Optional[ExtraLevel] = None
    family_income_category: Optional[IncomeCat] = None


class StudentIdentity(BaseModel):
    student_id: str = Field(..., min_length=1, max_length=40)
    student_name: str = Field(..., min_length=2, max_length=80)

    @field_validator("student_id")
    @classmethod
    def _id(cls, v: str) -> str:
        v = v.strip()
        if not ID_PATTERN.match(v):
            raise ValueError("Student ID may contain letters, digits, '-', '_', '.', '/' (max 40 chars)")
        return v

    @field_validator("student_name")
    @classmethod
    def _name(cls, v: str) -> str:
        v = " ".join(v.split())
        if len(v) < 2:
            raise ValueError("Student name must have at least 2 characters")
        return v


class PredictRequest(StudentIdentity, StudentFeatures):
    model_config = ConfigDict(extra="forbid")
    save_student: bool = True


class StudentCreate(StudentIdentity, StudentFeatures):
    model_config = ConfigDict(extra="forbid")


class ActivateBuiltin(BaseModel):
    source: Literal["uci", "synthetic"]
