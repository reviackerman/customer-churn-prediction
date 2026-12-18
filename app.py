import json
from pathlib import Path
from typing import Any

import flet as ft
import joblib
import pandas as pd

from train_model import (
    ALL_FEATURES,
    DECISION_THRESHOLD,
    METRICS_PATH,
    MODEL_PATH,
    train_and_evaluate,
)

DEFAULT_CUSTOMER: dict[str, Any] = {
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "Yes",
    "Dependents": "No",
    "tenure": 12,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "OnlineBackup": "No",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "Yes",
    "StreamingMovies": "No",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 75.5,
    "TotalCharges": 906.0,
}

DROPDOWN_OPTIONS: dict[str, tuple[str, list[str]]] = {
    "gender": ("Giới tính (gender)", ["Female", "Male"]),
    "SeniorCitizen": ("Người cao tuổi (SeniorCitizen)", ["0", "1"]),
    "Partner": ("Có bạn đời (Partner)", ["Yes", "No"]),
    "Dependents": ("Người phụ thuộc (Dependents)", ["Yes", "No"]),
    "PhoneService": ("Dịch vụ điện thoại (PhoneService)", ["Yes", "No"]),
    "MultipleLines": ("Nhiều đường dây (MultipleLines)", ["No", "Yes", "No phone service"]),
    "InternetService": ("Dịch vụ Internet (InternetService)", ["Fiber optic", "DSL", "No"]),
    "OnlineSecurity": ("Bảo mật trực tuyến (OnlineSecurity)", ["No", "Yes", "No internet service"]),
    "OnlineBackup": ("Sao lưu trực tuyến (OnlineBackup)", ["No", "Yes", "No internet service"]),
    "DeviceProtection": ("Bảo vệ thiết bị (DeviceProtection)", ["No", "Yes", "No internet service"]),
    "TechSupport": ("Hỗ trợ kỹ thuật (TechSupport)", ["No", "Yes", "No internet service"]),
    "StreamingTV": ("Truyền hình (StreamingTV)", ["No", "Yes", "No internet service"]),
    "StreamingMovies": ("Xem phim (StreamingMovies)", ["No", "Yes", "No internet service"]),
    "Contract": ("Loại hợp đồng (Contract)", ["Month-to-month", "One year", "Two year"]),
    "PaperlessBilling": ("Hóa đơn điện tử (PaperlessBilling)", ["Yes", "No"]),
    "PaymentMethod": (
        "Thanh toán (PaymentMethod)",
        [
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)",
        ],
    ),
}


def ensure_artifacts() -> tuple[Any, dict[str, Any]]:
    """Load trained model and metrics, training first if missing."""
    if not MODEL_PATH.exists() or not METRICS_PATH.exists():
        metadata = train_and_evaluate()
    else:
        metadata = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    model = joblib.load(MODEL_PATH)
    return model, metadata


def explain_customer_factors(data: dict[str, Any]) -> list[str]:
    """Return human-readable risk/protective notes for the input customer profile."""
    notes: list[str] = []
    if data["Contract"] == "Month-to-month":
        notes.append("Hợp đồng theo tháng (Month-to-month) thường có tỷ lệ rời bỏ cao hơn.")
    else:
        notes.append(f"Hợp đồng dài hạn ({data['Contract']}) giúp giảm nguy cơ rời bỏ.")

    if float(data["tenure"]) <= 12:
        notes.append("Thời gian gắn bó (tenure) ngắn (<= 12 tháng) là yếu tố rủi ro cao.")
    elif float(data["tenure"]) >= 36:
        notes.append("Khách hàng gắn bó lâu năm (>= 36 tháng) thường ổn định.")

    if data["InternetService"] == "Fiber optic":
        notes.append("Gói Fiber optic có chi phí và tỷ lệ churn cao hơn mức trung bình.")

    if data["PaymentMethod"] == "Electronic check":
        notes.append("Thanh toán qua Electronic check thường đi kèm rủi ro churn cao hơn.")

    if data["OnlineSecurity"] == "No" and data["TechSupport"] == "No" and data["InternetService"] != "No":
        notes.append("Chưa đăng ký OnlineSecurity và TechSupport.")

    return notes[:4]


def main(page: ft.Page) -> None:
    page.title = "Customer churn prediction"
    page.theme_mode = ft.ThemeMode.LIGHT
    page.padding = 20
    page.bgcolor = ft.Colors.GREY_50
    page.window.width = 1180
    page.window.height = 820

    model, metadata = ensure_artifacts()
    state = {"model": model, "metadata": metadata}

    # --- Form controls for Tab 1 ---
    dropdowns: dict[str, ft.Dropdown] = {}
    for field, (label, choices) in DROPDOWN_OPTIONS.items():
        dropdowns[field] = ft.Dropdown(
            label=label,
            value=str(DEFAULT_CUSTOMER[field]),
            options=[ft.dropdown.Option(key=c, text=c) for c in choices],
            width=260,
            dense=True,
        )

    tenure_field = ft.TextField(
        label="Số tháng gắn bó - tenure (0–72)",
        value=str(DEFAULT_CUSTOMER["tenure"]),
        width=260,
        dense=True,
        keyboard_type=ft.KeyboardType.NUMBER,
    )
    monthly_field = ft.TextField(
        label="Cước hàng tháng - MonthlyCharges ($)",
        value=str(DEFAULT_CUSTOMER["MonthlyCharges"]),
        width=260,
        dense=True,
        keyboard_type=ft.KeyboardType.NUMBER,
    )
    total_field = ft.TextField(
        label="Tổng cước - TotalCharges ($)",
        value=str(DEFAULT_CUSTOMER["TotalCharges"]),
        width=260,
        dense=True,
        keyboard_type=ft.KeyboardType.NUMBER,
    )

    # --- Prediction result controls ---
    result_badge = ft.Container(
        padding=ft.Padding.symmetric(horizontal=16, vertical=10),
        border_radius=10,
        bgcolor=ft.Colors.BLUE_GREY_50,
        content=ft.Text(
            "Chưa dự đoán",
            size=18,
            weight=ft.FontWeight.BOLD,
            color=ft.Colors.BLUE_GREY_800,
        ),
    )
    prob_text = ft.Text("Xác suất Churn: --%", size=16, weight=ft.FontWeight.W_600)
    stay_text = ft.Text("Xác suất Ở lại: --%", size=14, color=ft.Colors.GREY_700)
    threshold_text = ft.Text(
        f"Ngưỡng quyết định cố định: {DECISION_THRESHOLD:.2f}",
        size=12,
        color=ft.Colors.GREY_600,
    )
    prob_bar = ft.ProgressBar(value=0.0, bar_height=12, border_radius=6)
    factors_col = ft.Column(spacing=6)
    error_text = ft.Text("", color=ft.Colors.RED_600, size=13, visible=False)

    def read_input_dict() -> dict[str, Any]:
        tenure_val = max(0, int(float(tenure_field.value or 0)))
        monthly_val = max(0.0, float(monthly_field.value or 0.0))
        total_val = max(0.0, float(total_field.value or 0.0))
        row: dict[str, Any] = {
            "SeniorCitizen": int(dropdowns["SeniorCitizen"].value or "0"),
            "tenure": tenure_val,
            "MonthlyCharges": monthly_val,
            "TotalCharges": total_val,
        }
        for key, dd in dropdowns.items():
            if key != "SeniorCitizen":
                row[key] = dd.value
        return row

    def run_prediction(_: Any = None) -> None:
        error_text.visible = False
        try:
            sample = read_input_dict()
        except ValueError:
            error_text.value = "Vui lòng nhập số hợp lệ cho tenure, MonthlyCharges và TotalCharges."
            error_text.visible = True
            page.update()
            return

        df_input = pd.DataFrame([sample], columns=ALL_FEATURES)
        prob_churn = float(state["model"].predict_proba(df_input)[0][1])
        pred_label = 1 if prob_churn >= DECISION_THRESHOLD else 0
        prob_stay = 1.0 - prob_churn

        if pred_label == 1:
            result_badge.bgcolor = ft.Colors.RED_50
            result_badge.content = ft.Text(
                "NGUY CƠ RỜI BỎ CAO (Yes)",
                size=18,
                weight=ft.FontWeight.BOLD,
                color=ft.Colors.RED_700,
            )
            prob_bar.color = ft.Colors.RED_600
        else:
            result_badge.bgcolor = ft.Colors.GREEN_50
            result_badge.content = ft.Text(
                "KHÔNG RỜI BỎ / ỔN ĐỊNH (No)",
                size=18,
                weight=ft.FontWeight.BOLD,
                color=ft.Colors.GREEN_700,
            )
            prob_bar.color = ft.Colors.GREEN_600

        prob_text.value = f"Xác suất Churn: {prob_churn * 100:.1f}%"
        stay_text.value = f"Xác suất Ở lại: {prob_stay * 100:.1f}%"
        prob_bar.value = prob_churn

        factors_col.controls = [
            ft.Text(f"• {note}", size=13, color=ft.Colors.GREY_800)
            for note in explain_customer_factors(sample)
        ]
        page.update()

    def apply_profile(profile: dict[str, Any]) -> None:
        for key, dd in dropdowns.items():
            if key in profile:
                dd.value = str(profile[key])
        tenure_field.value = str(profile["tenure"])
        monthly_field.value = str(profile["MonthlyCharges"])
        total_field.value = str(profile["TotalCharges"])
        run_prediction()

    def load_high_risk(_: Any) -> None:
        apply_profile(state["metadata"]["samples"]["high_risk"])

    def load_low_risk(_: Any) -> None:
        apply_profile(state["metadata"]["samples"]["low_risk"])

    def reset_form(_: Any) -> None:
        apply_profile(DEFAULT_CUSTOMER)

    # --- Build Tab 1 Layout ---
    form_card = ft.Container(
        bgcolor=ft.Colors.WHITE,
        padding=18,
        border_radius=12,
        border=ft.Border.all(1, ft.Colors.GREY_200),
        expand=True,
        content=ft.Column(
            scroll=ft.ScrollMode.AUTO,
            spacing=14,
            controls=[
                ft.Row(
                    wrap=True,
                    spacing=8,
                    controls=[
                        ft.OutlinedButton(
                            content="Mẫu rủi ro cao (Test)",
                            icon=ft.Icons.WARNING_AMBER_ROUNDED,
                            on_click=load_high_risk,
                        ),
                        ft.OutlinedButton(
                            content="Mẫu trung thành (Test)",
                            icon=ft.Icons.VERIFIED_USER_OUTLINED,
                            on_click=load_low_risk,
                        ),
                        ft.OutlinedButton(
                            content="Mặc định",
                            icon=ft.Icons.RESTART_ALT,
                            on_click=reset_form,
                        ),
                    ],
                ),
                ft.Divider(height=1),
                ft.Text("1. Thông tin khách hàng & Thời gian sử dụng", weight=ft.FontWeight.BOLD, size=14),
                ft.Row(
                    wrap=True,
                    spacing=12,
                    controls=[
                        dropdowns["gender"],
                        dropdowns["SeniorCitizen"],
                        dropdowns["Partner"],
                        dropdowns["Dependents"],
                        tenure_field,
                    ],
                ),
                ft.Text("2. Dịch vụ viễn thông & Internet", weight=ft.FontWeight.BOLD, size=14),
                ft.Row(
                    wrap=True,
                    spacing=12,
                    controls=[
                        dropdowns["PhoneService"],
                        dropdowns["MultipleLines"],
                        dropdowns["InternetService"],
                        dropdowns["OnlineSecurity"],
                        dropdowns["OnlineBackup"],
                        dropdowns["DeviceProtection"],
                        dropdowns["TechSupport"],
                        dropdowns["StreamingTV"],
                        dropdowns["StreamingMovies"],
                    ],
                ),
                ft.Text("3. Hợp đồng & Chi phí", weight=ft.FontWeight.BOLD, size=14),
                ft.Row(
                    wrap=True,
                    spacing=12,
                    controls=[
                        dropdowns["Contract"],
                        dropdowns["PaperlessBilling"],
                        dropdowns["PaymentMethod"],
                        monthly_field,
                        total_field,
                    ],
                ),
                error_text,
                ft.Row(
                    controls=[
                        ft.FilledButton(
                            content="Dự đoán Churn",
                            icon=ft.Icons.ANALYTICS_OUTLINED,
                            on_click=run_prediction,
                        )
                    ]
                ),
            ],
        ),
    )

    result_card = ft.Container(
        width=360,
        bgcolor=ft.Colors.WHITE,
        padding=20,
        border_radius=12,
        border=ft.Border.all(1, ft.Colors.GREY_200),
        content=ft.Column(
            spacing=14,
            controls=[
                ft.Text("Kết quả dự đoán", size=17, weight=ft.FontWeight.BOLD),
                result_badge,
                ft.Column(
                    spacing=6,
                    controls=[prob_text, prob_bar, stay_text, threshold_text],
                ),
                ft.Divider(height=1),
                ft.Text("Nhận xét yếu tố chính", size=14, weight=ft.FontWeight.W_600),
                factors_col,
            ],
        ),
    )

    predict_tab_view = ft.Container(
        padding=ft.Padding.only(top=14),
        expand=True,
        content=ft.Row(
            expand=True,
            vertical_alignment=ft.CrossAxisAlignment.START,
            spacing=16,
            controls=[form_card, result_card],
        ),
    )

    # --- Tab 2: Evaluation & Split Info ---
    eval_container = ft.Column(scroll=ft.ScrollMode.AUTO, spacing=16, expand=True)

    def build_stat_card(title: str, value: str, subtitle: str, bg: str) -> ft.Container:
        return ft.Container(
            expand=True,
            bgcolor=bg,
            padding=14,
            border_radius=10,
            border=ft.Border.all(1, ft.Colors.GREY_200),
            content=ft.Column(
                spacing=4,
                controls=[
                    ft.Text(title, size=12, color=ft.Colors.GREY_700, weight=ft.FontWeight.W_600),
                    ft.Text(value, size=20, weight=ft.FontWeight.BOLD),
                    ft.Text(subtitle, size=12, color=ft.Colors.GREY_700),
                ],
            ),
        )

    def render_evaluation_tab() -> None:
        m = state["metadata"]
        ds = m["dataset"]
        sp = m["splits"]
        val_m = m["metrics"]["validation"]
        test_m = m["metrics"]["test"]
        cv_m = m["cv_train_val"]
        cv_mean = cv_m["mean"]
        cv_std = cv_m["std"]
        cm_test = test_m["confusion_matrix"]
        best_p = m["best_params"]
        threshold = m.get("decision_threshold", DECISION_THRESHOLD)

        metrics_table = ft.DataTable(
            border=ft.Border.all(1, ft.Colors.GREY_200),
            border_radius=8,
            heading_row_color=ft.Colors.BLUE_GREY_50,
            columns=[
                ft.DataColumn(ft.Text("Chỉ số (Metric)", weight=ft.FontWeight.BOLD)),
                ft.DataColumn(ft.Text("Validation (10%)", weight=ft.FontWeight.BOLD)),
                ft.DataColumn(
                    ft.Text(
                        f"5-Fold CV (Train+Val: {cv_m['total_samples']:,})",
                        weight=ft.FontWeight.BOLD,
                    )
                ),
                ft.DataColumn(ft.Text("Test (10%)", weight=ft.FontWeight.BOLD)),
            ],
            rows=[
                ft.DataRow(
                    cells=[
                        ft.DataCell(ft.Text("Accuracy")),
                        ft.DataCell(ft.Text(f"{val_m['accuracy'] * 100:.2f}%")),
                        ft.DataCell(ft.Text(f"{cv_mean['accuracy'] * 100:.2f}% ± {cv_std['accuracy'] * 100:.2f}%")),
                        ft.DataCell(ft.Text(f"{test_m['accuracy'] * 100:.2f}%")),
                    ]
                ),
                ft.DataRow(
                    cells=[
                        ft.DataCell(ft.Text("Precision (Churn=Yes)")),
                        ft.DataCell(ft.Text(f"{val_m['precision'] * 100:.2f}%")),
                        ft.DataCell(ft.Text(f"{cv_mean['precision'] * 100:.2f}% ± {cv_std['precision'] * 100:.2f}%")),
                        ft.DataCell(ft.Text(f"{test_m['precision'] * 100:.2f}%")),
                    ]
                ),
                ft.DataRow(
                    cells=[
                        ft.DataCell(ft.Text("Recall (Churn=Yes)")),
                        ft.DataCell(ft.Text(f"{val_m['recall'] * 100:.2f}%")),
                        ft.DataCell(ft.Text(f"{cv_mean['recall'] * 100:.2f}% ± {cv_std['recall'] * 100:.2f}%")),
                        ft.DataCell(ft.Text(f"{test_m['recall'] * 100:.2f}%")),
                    ]
                ),
                ft.DataRow(
                    cells=[
                        ft.DataCell(ft.Text("F1-Score")),
                        ft.DataCell(ft.Text(f"{val_m['f1'] * 100:.2f}%")),
                        ft.DataCell(ft.Text(f"{cv_mean['f1'] * 100:.2f}% ± {cv_std['f1'] * 100:.2f}%")),
                        ft.DataCell(ft.Text(f"{test_m['f1'] * 100:.2f}%")),
                    ]
                ),
                ft.DataRow(
                    cells=[
                        ft.DataCell(ft.Text("ROC-AUC")),
                        ft.DataCell(ft.Text(f"{val_m['roc_auc']:.4f}")),
                        ft.DataCell(ft.Text(f"{cv_mean['roc_auc']:.4f} ± {cv_std['roc_auc']:.4f}")),
                        ft.DataCell(ft.Text(f"{test_m['roc_auc']:.4f}")),
                    ]
                ),
                ft.DataRow(
                    cells=[
                        ft.DataCell(ft.Text("PR-AUC (Avg Precision)", weight=ft.FontWeight.W_600)),
                        ft.DataCell(ft.Text(f"{val_m['pr_auc']:.4f}", weight=ft.FontWeight.W_600)),
                        ft.DataCell(ft.Text(f"{cv_mean['pr_auc']:.4f} ± {cv_std['pr_auc']:.4f}", weight=ft.FontWeight.W_600)),
                        ft.DataCell(ft.Text(f"{test_m['pr_auc']:.4f}", weight=ft.FontWeight.W_600)),
                    ]
                ),
            ],
        )

        def build_cm_cell(value: int, tag: str, is_correct: bool) -> ft.Container:
            bg = ft.Colors.GREEN_50 if is_correct else ft.Colors.RED_50
            fg = ft.Colors.GREEN_800 if is_correct else ft.Colors.RED_700
            return ft.Container(
                padding=ft.Padding.symmetric(horizontal=14, vertical=6),
                border_radius=6,
                bgcolor=bg,
                alignment=ft.Alignment.CENTER,
                content=ft.Column(
                    spacing=1,
                    horizontal_alignment=ft.CrossAxisAlignment.CENTER,
                    controls=[
                        ft.Text(str(value), size=16, weight=ft.FontWeight.BOLD, color=fg),
                        ft.Text(tag, size=11, color=fg),
                    ],
                ),
            )

        confusion_table = ft.DataTable(
            border=ft.Border.all(1, ft.Colors.GREY_200),
            border_radius=8,
            heading_row_color=ft.Colors.BLUE_GREY_50,
            horizontal_lines=ft.BorderSide(1, ft.Colors.GREY_200),
            vertical_lines=ft.BorderSide(1, ft.Colors.GREY_200),
            data_row_min_height=62,
            data_row_max_height=70,
            columns=[
                ft.DataColumn(ft.Text("Thực tế \\ Dự đoán", weight=ft.FontWeight.BOLD)),
                ft.DataColumn(ft.Text("Dự đoán: No", weight=ft.FontWeight.BOLD)),
                ft.DataColumn(ft.Text("Dự đoán: Yes", weight=ft.FontWeight.BOLD)),
            ],
            rows=[
                ft.DataRow(
                    cells=[
                        ft.DataCell(ft.Text("Thực tế: No", weight=ft.FontWeight.W_600)),
                        ft.DataCell(build_cm_cell(cm_test[0][0], "True Negative", True)),
                        ft.DataCell(build_cm_cell(cm_test[0][1], "False Positive", False)),
                    ]
                ),
                ft.DataRow(
                    cells=[
                        ft.DataCell(ft.Text("Thực tế: Yes", weight=ft.FontWeight.W_600)),
                        ft.DataCell(build_cm_cell(cm_test[1][0], "False Negative", False)),
                        ft.DataCell(build_cm_cell(cm_test[1][1], "True Positive", True)),
                    ]
                ),
            ],
        )

        max_imp = max((item["importance"] for item in m["top_features"]), default=1.0)
        feature_bars = [
            ft.Row(
                alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
                controls=[
                    ft.Text(item["feature"], width=270, size=13),
                    ft.ProgressBar(
                        value=item["importance"] / max_imp if max_imp else 0,
                        expand=True,
                        bar_height=10,
                        border_radius=5,
                    ),
                    ft.Text(f"{item['importance']:.4f}", width=65, text_align=ft.TextAlign.RIGHT, size=13),
                ],
            )
            for item in m["top_features"]
        ]

        def retrain_clicked(_: Any) -> None:
            new_meta = train_and_evaluate()
            state["model"] = joblib.load(MODEL_PATH)
            state["metadata"] = new_meta
            render_evaluation_tab()
            run_prediction()
            page.update()

        eval_container.controls = [
            ft.Row(
                spacing=12,
                controls=[
                    build_stat_card(
                        "Tổng dữ liệu",
                        f"{ds['total_rows']:,} dòng",
                        f"Churn: {ds['churn_yes']:,} ({ds['churn_rate']*100:.2f}%)",
                        ft.Colors.WHITE,
                    ),
                    build_stat_card(
                        "Train (80%)",
                        f"{sp['train']['rows']:,} dòng",
                        f"Tỷ lệ: {sp['train']['ratio']*100:.1f}% | Churn: {sp['train']['churn_rate']*100:.2f}%",
                        ft.Colors.BLUE_50,
                    ),
                    build_stat_card(
                        "Validation (10%)",
                        f"{sp['validation']['rows']:,} dòng",
                        f"Tỷ lệ: {sp['validation']['ratio']*100:.1f}% | Churn: {sp['validation']['churn_rate']*100:.2f}%",
                        ft.Colors.AMBER_50,
                    ),
                    build_stat_card(
                        "Test (10%)",
                        f"{sp['test']['rows']:,} dòng",
                        f"Tỷ lệ: {sp['test']['ratio']*100:.1f}% | Churn: {sp['test']['churn_rate']*100:.2f}%",
                        ft.Colors.GREEN_50,
                    ),
                ],
            ),
            ft.Container(
                bgcolor=ft.Colors.WHITE,
                padding=16,
                border_radius=12,
                border=ft.Border.all(1, ft.Colors.GREY_200),
                content=ft.Column(
                    spacing=10,
                    controls=[
                        ft.Row(
                            alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
                            controls=[
                                ft.Text("Kết quả đánh giá Random Forest", size=16, weight=ft.FontWeight.BOLD),
                                ft.OutlinedButton(
                                    content="Huấn luyện lại mô hình",
                                    icon=ft.Icons.REFRESH,
                                    on_click=retrain_clicked,
                                ),
                            ],
                        ),
                        ft.Text(
                            f"Siêu tham số tốt nhất (chọn theo F1-Score trên Validation): "
                            f"n_estimators={best_p['n_estimators']}, "
                            f"max_depth={best_p['max_depth']}, "
                            f"min_samples_leaf={best_p['min_samples_leaf']}, "
                            f"class_weight={best_p['class_weight']} | "
                            f"Ngưỡng quyết định: {threshold:.2f} | "
                            f"TotalCharges rỗng = {ds.get('total_charges_fill_value', 0.0)}",
                            size=13,
                            color=ft.Colors.GREY_800,
                        ),
                        ft.Row(
                            vertical_alignment=ft.CrossAxisAlignment.START,
                            wrap=True,
                            spacing=24,
                            controls=[
                                metrics_table,
                                ft.Column(
                                    spacing=8,
                                    controls=[
                                        ft.Text(
                                            f"Confusion Matrix (Tập Test - {sp['test']['rows']} mẫu)",
                                            weight=ft.FontWeight.BOLD,
                                        ),
                                        confusion_table,
                                    ],
                                ),
                            ],
                        ),
                    ],
                ),
            ),
            ft.Container(
                bgcolor=ft.Colors.WHITE,
                padding=16,
                border_radius=12,
                border=ft.Border.all(1, ft.Colors.GREY_200),
                content=ft.Column(
                    spacing=10,
                    controls=[
                        ft.Text("Top 10 đặc trưng quan trọng nhất (Feature Importances)", size=16, weight=ft.FontWeight.BOLD),
                        *feature_bars,
                    ],
                ),
            ),
        ]

    render_evaluation_tab()
    run_prediction()

    eval_tab_view = ft.Container(
        padding=ft.Padding.only(top=14),
        expand=True,
        content=eval_container,
    )

    header = ft.Row(
        alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
        controls=[
            ft.Column(
                spacing=2,
                controls=[
                    ft.Text(
                        "Dự đoán khách hàng rời bỏ (Customer churn prediction)",
                        size=22,
                        weight=ft.FontWeight.BOLD,
                    ),
                    ft.Text(
                        "Dataset: blastchar/telco-customer-churn (7,043 khách hàng)",
                        size=13,
                        color=ft.Colors.GREY_700,
                    ),
                ],
            ),
        ],
    )

    tabs = ft.Tabs(
        length=2,
        selected_index=0,
        expand=True,
        content=ft.Column(
            expand=True,
            controls=[
                ft.TabBar(
                    tabs=[
                        ft.Tab(label="Dự đoán khách hàng", icon=ft.Icons.PERSON_SEARCH),
                        ft.Tab(label="Đánh giá mô hình", icon=ft.Icons.BAR_CHART),
                    ]
                ),
                ft.TabBarView(
                    expand=True,
                    controls=[predict_tab_view, eval_tab_view],
                ),
            ],
        ),
    )

    page.add(ft.Column(expand=True, spacing=12, controls=[header, tabs]))


if __name__ == "__main__":
    ft.run(main)
