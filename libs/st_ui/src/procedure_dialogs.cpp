#include "st/ui/procedure_dialogs.hpp"

#include <QComboBox>
#include <QDialogButtonBox>
#include <QDoubleSpinBox>
#include <QFormLayout>
#include <QGroupBox>
#include <QHBoxLayout>
#include <QInputDialog>
#include <QLabel>
#include <QPushButton>
#include <QScrollArea>
#include <QSpinBox>
#include <QVBoxLayout>

#include <algorithm>
#include <limits>

namespace st::ui {

ProcedureInputDialog::ProcedureInputDialog(
    const st::engine::ProcedureMetadata& meta,
    const std::vector<st::engine::InputFieldSpec>& fields,
    const st::model::DataBook& databook,
    const st::engine::ProcedureRequest& initial,
    QWidget* parent)
    : QDialog(parent), fields_(fields) {
    setWindowTitle(QStringLiteral("%1 — Data Input").arg(QString::fromStdString(meta.display_name)));
    resize(660, 440);

    auto* mainLayout = new QVBoxLayout(this);

    auto* desc = new QLabel(QString::fromStdString(meta.summary), this);
    desc->setWordWrap(true);
    desc->setStyleSheet(QStringLiteral("color: #475569; margin-bottom: 6px;"));
    mainLayout->addWidget(desc);

    auto* body = new QHBoxLayout();

    // Left: Variable list
    auto* leftCol = new QVBoxLayout();
    leftCol->addWidget(new QLabel(QStringLiteral("Variables (active sheet):"), this));
    varList_ = new QListWidget(this);
    const auto cols = databook.list_columns(initial.preferences.sort_variable_names, true);
    for (const auto& c : cols) {
        varList_->addItem(QString::fromStdString(c));
    }
    if (varList_->count() > 0) varList_->setCurrentRow(0);
    leftCol->addWidget(varList_, 1);
    body->addLayout(leftCol, 2);

    // Right: Schema input fields with arrow buttons
    auto* rightBox = new QGroupBox(QStringLiteral("Analysis Inputs"), this);
    auto* rightForm = new QVBoxLayout(rightBox);

    for (const auto& f : fields_) {
        const bool isList = (f.kind == st::engine::InputKind::NumericColumnList ||
                             f.kind == st::engine::InputKind::AnyColumnList);
        auto* lbl = new QLabel(QStringLiteral("%1%2:")
                                   .arg(QString::fromStdString(f.label))
                                   .arg(f.required ? QStringLiteral(" *") : QString()),
                               rightBox);
        if (!f.description.empty()) lbl->setToolTip(QString::fromStdString(f.description));
        rightForm->addWidget(lbl);

        auto* row = new QHBoxLayout();
        auto* arrowBtn = new QPushButton(QStringLiteral("\u2192"), rightBox);
        arrowBtn->setFixedWidth(34);
        auto* edit = new QLineEdit(rightBox);
        edit->setPlaceholderText(QString::fromStdString(f.description));
        const std::string initVal = initial.input_str(f.key, f.default_value);
        edit->setText(QString::fromStdString(initVal));

        auto* clearBtn = new QPushButton(QStringLiteral("\u00D7"), rightBox);
        clearBtn->setFixedWidth(26);

        row->addWidget(arrowBtn);
        row->addWidget(edit, 1);
        row->addWidget(clearBtn);
        rightForm->addLayout(row);

        fieldEdits_[f.key] = edit;
        if (!lastFocusedEdit_) lastFocusedEdit_ = edit;
        connect(edit, &QLineEdit::textEdited, this, [this, edit](const QString&) {
            lastFocusedEdit_ = edit;
        });

        connect(arrowBtn, &QPushButton::clicked, this, [this, edit, isList]() {
            lastFocusedEdit_ = edit;
            auto* cur = varList_->currentItem();
            if (!cur) return;
            const QString name = cur->text();
            if (isList && !edit->text().trimmed().isEmpty()) {
                edit->setText(edit->text().trimmed() + QStringLiteral(", ") + name);
            } else {
                edit->setText(name);
            }
        });
        connect(clearBtn, &QPushButton::clicked, edit, &QLineEdit::clear);
    }

    // Select expression + Transform button
    rightForm->addSpacing(8);
    auto* selLabel = new QLabel(QStringLiteral("Select (row filter expression):"), rightBox);
    rightForm->addWidget(selLabel);
    selectEdit_ = new QLineEdit(rightBox);
    selectEdit_->setPlaceholderText(QStringLiteral("e.g. Gender = \"Female\" AND Temperature > 98.0"));
    selectEdit_->setText(QString::fromStdString(initial.select_expr));
    rightForm->addWidget(selectEdit_);

    auto* transformBtn = new QPushButton(QStringLiteral("Wrap in Transform..."), rightBox);
    connect(transformBtn, &QPushButton::clicked, this, [this]() {
        if (fieldEdits_.empty()) return;
        const QStringList funcs{QStringLiteral("LOG"), QStringLiteral("SQRT"),
                                QStringLiteral("ABS"), QStringLiteral("EXP"),
                                QStringLiteral("STANDARDIZE")};
        bool ok = false;
        const QString fn = QInputDialog::getItem(this, QStringLiteral("Transform"),
                                                 QStringLiteral("Function:"), funcs, 0, false, &ok);
        if (!ok) return;
        QLineEdit* target = lastFocusedEdit_;
        if (!target || target->text().trimmed().isEmpty()) {
            for (const auto& [k, ed] : fieldEdits_) {
                (void)k;
                if (!ed->text().trimmed().isEmpty()) {
                    target = ed;
                    break;
                }
            }
        }
        if (target && !target->text().trimmed().isEmpty()) {
            target->setText(QStringLiteral("%1(%2)").arg(fn, target->text().trimmed()));
        }
    });
    rightForm->addWidget(transformBtn);
    rightForm->addStretch(1);

    body->addWidget(rightBox, 3);
    mainLayout->addLayout(body, 1);

    auto* buttons = new QDialogButtonBox(QDialogButtonBox::Ok | QDialogButtonBox::Cancel, this);
    connect(buttons, &QDialogButtonBox::accepted, this, &QDialog::accept);
    connect(buttons, &QDialogButtonBox::rejected, this, &QDialog::reject);
    mainLayout->addWidget(buttons);
}

std::map<std::string, std::string> ProcedureInputDialog::selectedInputs() const {
    std::map<std::string, std::string> out;
    for (const auto& [k, edit] : fieldEdits_) {
        const std::string v = edit->text().trimmed().toStdString();
        if (!v.empty()) out[k] = v;
    }
    return out;
}

std::string ProcedureInputDialog::selectExpression() const {
    return selectEdit_ ? selectEdit_->text().trimmed().toStdString() : std::string{};
}

ProcedureOptionsDialog::ProcedureOptionsDialog(
    const st::engine::ProcedureMetadata& meta,
    const std::vector<st::engine::OptionSpec>& specs,
    const nlohmann::json& initial,
    QWidget* parent)
    : QDialog(parent), specs_(specs) {
    setWindowTitle(QStringLiteral("%1 — Analysis Options").arg(QString::fromStdString(meta.display_name)));
    resize(480, 380);

    auto* layout = new QVBoxLayout(this);
    auto* scroll = new QScrollArea(this);
    scroll->setWidgetResizable(true);
    auto* container = new QWidget(scroll);
    auto* form = new QFormLayout(container);

    for (const auto& o : specs_) {
        const nlohmann::json val = (initial.is_object() && initial.contains(o.key))
            ? initial[o.key] : o.default_value;
        const QString lbl = QString::fromStdString(o.label);

        switch (o.kind) {
            case st::engine::OptionKind::Bool: {
                auto* cb = new QCheckBox(container);
                cb->setChecked(val.is_boolean() ? val.get<bool>() : false);
                cb->setToolTip(QString::fromStdString(o.description));
                form->addRow(lbl, cb);
                widgets_[o.key] = cb;
                break;
            }
            case st::engine::OptionKind::Int: {
                auto* sb = new QSpinBox(container);
                if (o.has_bounds) {
                    sb->setRange(static_cast<int>(o.min_val), static_cast<int>(o.max_val));
                } else {
                    sb->setRange(-1000000, 1000000);
                }
                sb->setValue(val.is_number() ? static_cast<int>(val.get<double>()) : 0);
                sb->setToolTip(QString::fromStdString(o.description));
                form->addRow(lbl, sb);
                widgets_[o.key] = sb;
                break;
            }
            case st::engine::OptionKind::Double: {
                auto* ds = new QDoubleSpinBox(container);
                ds->setDecimals(4);
                if (o.has_bounds) {
                    ds->setRange(o.min_val, o.max_val);
                } else {
                    ds->setRange(-1e12, 1e12);
                }
                ds->setValue(val.is_number() ? val.get<double>() : 0.0);
                ds->setToolTip(QString::fromStdString(o.description));
                form->addRow(lbl, ds);
                widgets_[o.key] = ds;
                break;
            }
            case st::engine::OptionKind::Enum: {
                auto* combo = new QComboBox(container);
                for (const auto& ch : o.enum_choices) {
                    combo->addItem(QString::fromStdString(ch));
                }
                if (val.is_string()) {
                    const int idx = combo->findText(QString::fromStdString(val.get<std::string>()));
                    if (idx >= 0) combo->setCurrentIndex(idx);
                }
                combo->setToolTip(QString::fromStdString(o.description));
                form->addRow(lbl, combo);
                widgets_[o.key] = combo;
                break;
            }
            case st::engine::OptionKind::String: {
                auto* le = new QLineEdit(container);
                if (val.is_string()) le->setText(QString::fromStdString(val.get<std::string>()));
                le->setToolTip(QString::fromStdString(o.description));
                form->addRow(lbl, le);
                widgets_[o.key] = le;
                break;
            }
        }
    }

    scroll->setWidget(container);
    layout->addWidget(scroll, 1);

    auto* buttons = new QDialogButtonBox(QDialogButtonBox::Ok | QDialogButtonBox::Cancel, this);
    connect(buttons, &QDialogButtonBox::accepted, this, &QDialog::accept);
    connect(buttons, &QDialogButtonBox::rejected, this, &QDialog::reject);
    layout->addWidget(buttons);
}

nlohmann::json ProcedureOptionsDialog::optionsJson() const {
    nlohmann::json out = nlohmann::json::object();
    for (const auto& o : specs_) {
        auto it = widgets_.find(o.key);
        if (it == widgets_.end()) continue;
        QWidget* w = it->second;
        switch (o.kind) {
            case st::engine::OptionKind::Bool:
                out[o.key] = qobject_cast<QCheckBox*>(w)->isChecked();
                break;
            case st::engine::OptionKind::Int:
                out[o.key] = qobject_cast<QSpinBox*>(w)->value();
                break;
            case st::engine::OptionKind::Double:
                out[o.key] = qobject_cast<QDoubleSpinBox*>(w)->value();
                break;
            case st::engine::OptionKind::Enum:
                out[o.key] = qobject_cast<QComboBox*>(w)->currentText().toStdString();
                break;
            case st::engine::OptionKind::String:
                out[o.key] = qobject_cast<QLineEdit*>(w)->text().toStdString();
                break;
        }
    }
    return out;
}

TablesGraphsDialog::TablesGraphsDialog(
    const st::engine::ProcedureMetadata& meta,
    const std::vector<st::engine::OutputPaneSpec>& panes,
    const std::vector<std::string>& initialEnabled,
    QWidget* parent)
    : QDialog(parent) {
    setWindowTitle(QStringLiteral("%1 — Tables and Graphs").arg(QString::fromStdString(meta.display_name)));
    resize(420, 360);

    auto* layout = new QVBoxLayout(this);
    auto* scroll = new QScrollArea(this);
    scroll->setWidgetResizable(true);
    auto* box = new QWidget(scroll);
    auto* v = new QVBoxLayout(box);

    for (const auto& p : panes) {
        const QString kindTag = (p.kind == st::engine::OutputKind::Plot) ? QStringLiteral("[Plot] ")
            : (p.kind == st::engine::OutputKind::SummaryText ? QStringLiteral("[Text] ") : QStringLiteral("[Table] "));
        auto* cb = new QCheckBox(kindTag + QString::fromStdString(p.title), box);
        const bool checked = initialEnabled.empty()
            ? p.default_enabled
            : (std::find(initialEnabled.begin(), initialEnabled.end(), p.key) != initialEnabled.end());
        cb->setChecked(checked);
        v->addWidget(cb);
        checks_.emplace_back(p.key, cb);
    }
    v->addStretch(1);
    scroll->setWidget(box);
    layout->addWidget(scroll, 1);

    auto* buttons = new QDialogButtonBox(QDialogButtonBox::Ok | QDialogButtonBox::Cancel, this);
    connect(buttons, &QDialogButtonBox::accepted, this, &QDialog::accept);
    connect(buttons, &QDialogButtonBox::rejected, this, &QDialog::reject);
    layout->addWidget(buttons);
}

std::vector<std::string> TablesGraphsDialog::enabledOutputs() const {
    std::vector<std::string> out;
    for (const auto& [k, cb] : checks_) {
        if (cb->isChecked()) out.push_back(k);
    }
    return out;
}

SaveResultsDialog::SaveResultsDialog(
    const st::engine::ProcedureMetadata& meta,
    const std::vector<st::engine::SaveItemSpec>& items,
    QWidget* parent)
    : QDialog(parent) {
    setWindowTitle(QStringLiteral("%1 — Save Results to DataBook").arg(QString::fromStdString(meta.display_name)));
    resize(460, 300);

    auto* layout = new QVBoxLayout(this);
    auto* form = new QFormLayout();

    for (const auto& item : items) {
        auto* cb = new QCheckBox(QString::fromStdString(item.label), this);
        cb->setChecked(true);
        auto* le = new QLineEdit(QString::fromStdString(item.default_column_name), this);
        form->addRow(cb, le);
        rows_.push_back({item.key, cb, le});
    }
    layout->addLayout(form);
    layout->addStretch(1);

    auto* buttons = new QDialogButtonBox(QDialogButtonBox::Ok | QDialogButtonBox::Cancel, this);
    connect(buttons, &QDialogButtonBox::accepted, this, &QDialog::accept);
    connect(buttons, &QDialogButtonBox::rejected, this, &QDialog::reject);
    layout->addWidget(buttons);
}

std::map<std::string, std::string> SaveResultsDialog::selectedMappings() const {
    std::map<std::string, std::string> out;
    for (const auto& r : rows_) {
        if (r.check && r.check->isChecked() && r.nameEdit) {
            out[r.key] = r.nameEdit->text().trimmed().toStdString();
        }
    }
    return out;
}

}  // namespace st::ui
