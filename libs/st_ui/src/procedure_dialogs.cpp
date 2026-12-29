#include "st/ui/procedure_dialogs.hpp"

#include "st/ui/look.hpp"
#include "st/ui/prompts.hpp"

#include <QApplication>
#include <QComboBox>
#include <QDialogButtonBox>
#include <QDir>
#include <QFontDatabase>
#include <QFormLayout>
#include <QGroupBox>
#include <QHBoxLayout>
#include <QKeyEvent>
#include <QPlainTextEdit>
#include <QScrollArea>
#include <QScrollBar>
#include <QSpinBox>
#include <QToolButton>
#include <QVBoxLayout>

#include <algorithm>
#include <cmath>
#include <limits>

namespace st::ui {

namespace {

using st::engine::InputKind;
using st::engine::OptionKind;
using st::engine::OptionSpec;
using nlohmann::json;

constexpr auto kInvalidStyle = "border: 1px solid #DC2626;";

[[nodiscard]] QLabel* make_error_label(QWidget* parent) {
    auto* l = new QLabel(parent);
    l->setObjectName(QStringLiteral("errorLabel"));
    l->setWordWrap(true);
    l->setTextFormat(Qt::PlainText);
    l->setStyleSheet(QStringLiteral("color: #DC2626;"));
    l->hide();
    return l;
}

void show_error(QLabel* label, const QString& text, QWidget* field = nullptr) {
    label->setText(text);
    label->setVisible(!text.isEmpty());
    if (field) {
        field->setStyleSheet(QLatin1String(kInvalidStyle));
        field->setFocus();
    }
}

[[nodiscard]] QString type_name(st::model::ColumnType t) {
    switch (t) {
        case st::model::ColumnType::Numeric:  return QStringLiteral("numeric");
        case st::model::ColumnType::Text:     return QStringLiteral("text");
        case st::model::ColumnType::DateTime: return QStringLiteral("date");
    }
    return {};
}

[[nodiscard]] bool is_list(InputKind k) {
    return k == InputKind::NumericColumnList || k == InputKind::AnyColumnList;
}

[[nodiscard]] QString number_text(double v) {
    return QString::number(v, 'g', QLocale::FloatingPointShortest);
}

// Value stored under `key`, ignoring case like the engine does.
[[nodiscard]] json find_option(const json& options, const std::string& key) {
    if (options.is_object()) {
        for (const auto& [k, v] : options.items()) {
            if (st::model::Datasheet::name_eq(k, key)) return v;
        }
    }
    return nullptr;
}

// The Python/R program of PYTHON_EXEC and R_EXEC has more than one line.
[[nodiscard]] bool is_program_text(const OptionSpec& o) {
    return o.kind == OptionKind::String && st::model::Datasheet::name_eq(o.key, "script");
}

[[nodiscard]] bool same_value(const json& a, const json& b) {
    if (a.is_number() && b.is_number()) return a.get<double>() == b.get<double>();
    return a == b;
}

}  // namespace

// =============================================================================
//  ProcedureInputDialog
// =============================================================================
ProcedureInputDialog::ProcedureInputDialog(
    const st::engine::ProcedureMetadata& meta,
    const std::vector<st::engine::InputFieldSpec>& fields,
    const st::model::DataBook& databook,
    const st::engine::ProcedureRequest& initial,
    QWidget* parent,
    std::vector<OptionSpec> options,
    std::optional<std::size_t> sheet)
    : QDialog(parent), meta_(meta), fields_(fields), optionSpecs_(std::move(options)),
      options_(initial.options) {
    setWindowTitle(QStringLiteral("%1 — Data Input").arg(QString::fromStdString(meta.display_name)));
    resizeToFit(*this, {720, 480});

    auto* mainLayout = new QVBoxLayout(this);

    auto* desc = new QLabel(QString::fromStdString(meta.summary), this);
    desc->setWordWrap(true);
    desc->setStyleSheet(QStringLiteral("color: #475569; margin-bottom: 6px;"));
    mainLayout->addWidget(desc);

    auto* body = new QHBoxLayout();

    // Left: variables of the sheet, then those of the other sheets as "B.name"
    const std::size_t home = sheet.value_or(databook.active_sheet_index());
    auto* leftCol = new QVBoxLayout();
    auto* varLabel = new QLabel(QStringLiteral("&Variables (sheet %1):")
                                    .arg(QLatin1Char(st::model::DataBook::sheet_letter(home))), this);
    leftCol->addWidget(varLabel);
    varList_ = new QListWidget(this);
    varLabel->setBuddy(varList_);
    varList_->setToolTip(QStringLiteral("Double-click or Enter puts the variable into the input used last."));
    varList_->installEventFilter(this);
    auto addSheet = [&](std::size_t index, const QString& prefix) {
        struct Var { QString name; QString type; };
        std::vector<Var> vars;
        for (const auto& c : databook.sheet(index).columns) {
            vars.push_back({prefix + QString::fromStdString(c.name), type_name(c.type)});
        }
        if (initial.preferences.sort_variable_names) {
            std::sort(vars.begin(), vars.end(), [](const Var& a, const Var& b) {
                return a.name.compare(b.name, Qt::CaseInsensitive) < 0;
            });
        }
        for (const auto& v : vars) {
            auto* item = new QListWidgetItem(QStringLiteral("%1  (%2)").arg(v.name, v.type), varList_);
            item->setData(Qt::UserRole, v.name);
        }
    };
    addSheet(home, QString());
    for (std::size_t i = 0; i < st::model::DataBook::kMaxSheets; ++i) {
        if (i != home) addSheet(i, QStringLiteral("%1.").arg(QLatin1Char(st::model::DataBook::sheet_letter(i))));
    }
    if (varList_->count() > 0) varList_->setCurrentRow(0);
    connect(varList_, &QListWidget::itemDoubleClicked, this,
            [this](QListWidgetItem*) { insertCurrentVariable(lastField_); });
    leftCol->addWidget(varList_, 1);
    body->addLayout(leftCol, 2);

    // Right: Schema input fields with arrow buttons
    auto* rightGroup = new QGroupBox(QStringLiteral("Analysis Inputs"), this);
    auto* scroll = new QScrollArea(rightGroup);
    scroll->setWidgetResizable(true);
    scroll->setFrameShape(QFrame::NoFrame);
    scroll->setFocusPolicy(Qt::NoFocus);
    (new QVBoxLayout(rightGroup))->addWidget(scroll);
    auto* rightBox = new QWidget(scroll);
    auto* rightForm = new QVBoxLayout(rightBox);

    for (const auto& f : fields_) {
        auto* lbl = new QLabel(QStringLiteral("%1%2:")
                                   .arg(QString::fromStdString(f.label))
                                   .arg(f.required ? QStringLiteral(" *") : QString()),
                               rightBox);
        if (!f.description.empty()) lbl->setToolTip(QString::fromStdString(f.description));
        rightForm->addWidget(lbl);

        auto* row = new QHBoxLayout();
        const QString field = QString::fromStdString(f.label);
        auto* arrowBtn = new QToolButton(rightBox);
        arrowBtn->setText(QStringLiteral("\u2192"));
        arrowBtn->setToolTip(QStringLiteral("Put the chosen variable into %1").arg(field));
        arrowBtn->setAccessibleName(arrowBtn->toolTip());
        auto* edit = new QLineEdit(rightBox);
        edit->setObjectName(QString::fromStdString(f.key));
        edit->setPlaceholderText(QString::fromStdString(f.description));
        edit->setText(QString::fromStdString(initial.input_str(f.key, f.default_value)));
        edit->setAccessibleName(field);
        // Long descriptions do not fit as a placeholder.
        edit->setToolTip(QString::fromStdString(f.description));

        auto* clearBtn = new QToolButton(rightBox);
        clearBtn->setText(QStringLiteral("\u00D7"));
        clearBtn->setToolTip(QStringLiteral("Clear %1").arg(field));
        clearBtn->setAccessibleName(clearBtn->toolTip());
        for (auto* b : {arrowBtn, clearBtn}) b->setFocusPolicy(Qt::StrongFocus);

        row->addWidget(arrowBtn);
        row->addWidget(edit, 1);
        row->addWidget(clearBtn);
        rightForm->addLayout(row);

        fieldEdits_[f.key] = edit;
        if (lastField_.empty()) lastField_ = f.key;
        connect(edit, &QLineEdit::textChanged, edit, [edit]() { edit->setStyleSheet(QString()); });
        connect(arrowBtn, &QToolButton::clicked, this, [this, key = f.key]() { insertCurrentVariable(key); });
        connect(clearBtn, &QToolButton::clicked, edit, &QLineEdit::clear);
    }
    connect(qApp, &QApplication::focusChanged, this, [this](QWidget*, QWidget* now) {
        for (const auto& [key, edit] : fieldEdits_) {
            if (edit == now) lastField_ = key;
        }
    });

    // Select expression + Transform button
    rightForm->addSpacing(8);
    auto* selectLabel = new QLabel(QStringLiteral("&Select (row filter expression):"), rightBox);
    rightForm->addWidget(selectLabel);
    selectEdit_ = new QLineEdit(rightBox);
    selectLabel->setBuddy(selectEdit_);
    selectEdit_->setPlaceholderText(QStringLiteral("e.g. Gender = \"Female\" AND Temperature > 98.0"));
    selectEdit_->setText(QString::fromStdString(initial.select_expr));
    rightForm->addWidget(selectEdit_);

    auto* transformBtn = new QPushButton(QStringLiteral("Wrap in Transform..."), rightBox);
    transformBtn->setAutoDefault(false);
    connect(transformBtn, &QPushButton::clicked, this, &ProcedureInputDialog::onTransform);
    rightForm->addWidget(transformBtn);
    rightForm->addStretch(1);
    scroll->setWidget(rightBox);

    body->addWidget(rightGroup, 3);
    mainLayout->addLayout(body, 1);

    error_ = make_error_label(this);
    mainLayout->addWidget(error_);

    auto* buttons = new QDialogButtonBox(QDialogButtonBox::Ok | QDialogButtonBox::Cancel, this);
    if (!optionSpecs_.empty()) {
        auto* optBtn = buttons->addButton(QStringLiteral("&Options..."), QDialogButtonBox::ActionRole);
        optBtn->setAutoDefault(false);
        connect(optBtn, &QPushButton::clicked, this, &ProcedureInputDialog::onOptions);
    }
    connect(buttons, &QDialogButtonBox::accepted, this, &ProcedureInputDialog::accept);
    connect(buttons, &QDialogButtonBox::rejected, this, &QDialog::reject);
    mainLayout->addWidget(buttons);
}

bool ProcedureInputDialog::eventFilter(QObject* watched, QEvent* event) {
    if (watched == varList_ && event->type() == QEvent::KeyPress) {
        const int key = static_cast<QKeyEvent*>(event)->key();
        if (key == Qt::Key_Return || key == Qt::Key_Enter) {
            insertCurrentVariable(lastField_);
            return true;  // not the OK button
        }
    }
    return QDialog::eventFilter(watched, event);
}

void ProcedureInputDialog::insertCurrentVariable(const std::string& key) {
    const auto it = fieldEdits_.find(key);
    const auto* cur = varList_->currentItem();
    if (it == fieldEdits_.end() || !cur) return;
    lastField_ = key;
    QLineEdit* edit = it->second;
    QString name = cur->data(Qt::UserRole).toString();
    const auto spec = std::find_if(fields_.begin(), fields_.end(), [&](const auto& f) { return f.key == key; });
    if (!is_list(spec->kind)) {
        edit->setText(name);
        return;
    }
    if (name.contains(QLatin1Char(',')) || name.contains(QLatin1Char(';'))) {
        name = QStringLiteral("\"%1\"").arg(name);
    }
    const QString old = edit->text().trimmed();
    edit->setText(old.isEmpty() ? name : old + QStringLiteral(", ") + name);
}

void ProcedureInputDialog::onTransform() {
    const QStringList funcs{QStringLiteral("LOG"), QStringLiteral("SQRT"),
                            QStringLiteral("ABS"), QStringLiteral("EXP"),
                            QStringLiteral("STANDARDIZE")};
    const auto fn = prompts().getItem(this, QStringLiteral("Transform"), QStringLiteral("Function:"), funcs);
    if (!fn) return;
    QLineEdit* target = nullptr;
    if (const auto it = fieldEdits_.find(lastField_); it != fieldEdits_.end()) target = it->second;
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
        target->setText(QStringLiteral("%1(%2)").arg(*fn, target->text().trimmed()));
    }
}

bool ProcedureInputDialog::onOptions() {
    ProcedureOptionsDialog dlg(meta_, optionSpecs_, options_, this);
    if (prompts().exec(dlg) != QDialog::Accepted) return false;
    options_ = dlg.optionsJson();
    show_error(error_, QString());
    return true;
}

void ProcedureInputDialog::accept() {
    for (const auto& f : fields_) {
        QLineEdit* edit = fieldEdits_.at(f.key);
        if (f.required && edit->text().trimmed().isEmpty()) {
            show_error(error_, QStringLiteral("'%1' is required.").arg(QString::fromStdString(f.label)), edit);
            return;
        }
    }
    if (!ProcedureOptionsDialog::missingRequired(optionSpecs_, options_).isEmpty()) {
        if (!onOptions()) {
            show_error(error_, QStringLiteral("Required option: %1. Use Options... to set it.")
                                   .arg(ProcedureOptionsDialog::missingRequired(optionSpecs_, options_)
                                            .join(QStringLiteral(", "))));
            return;
        }
    }
    QDialog::accept();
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

// =============================================================================
//  ProcedureOptionsDialog
// =============================================================================
ProcedureOptionsDialog::ProcedureOptionsDialog(
    const st::engine::ProcedureMetadata& meta,
    const std::vector<OptionSpec>& specs,
    const json& initial,
    QWidget* parent)
    : QDialog(parent), specs_(specs), extra_(json::object()) {
    setWindowTitle(QStringLiteral("%1 — Analysis Options").arg(QString::fromStdString(meta.display_name)));
    resizeToFit(*this, {560, 480});

    auto* layout = new QVBoxLayout(this);
    // R and many books write the moving average part with plus signs.
    if (std::any_of(specs_.begin(), specs_.end(), [](const auto& o) { return o.key == "ArimaQ"; })) {
        auto* hint = new QLabel(QStringLiteral("Moving average coefficients are reported for the model "
                                               "a(t) - \u03B81 a(t-1) - ..., so their signs are opposite to those of R."), this);
        hint->setObjectName(QStringLiteral("maSignHint"));
        hint->setWordWrap(true);
        layout->addWidget(hint);
    }
    auto* scroll = new QScrollArea(this);
    scroll->setWidgetResizable(true);
    auto* container = new QWidget(scroll);
    auto* form = new QFormLayout(container);

    if (initial.is_object()) {
        for (const auto& [k, v] : initial.items()) {
            const bool known = std::any_of(specs_.begin(), specs_.end(), [&, &key = k](const auto& o) {
                return st::model::Datasheet::name_eq(o.key, key);
            });
            if (!known) extra_[k] = v;
        }
    }

    for (const auto& o : specs_) {
        const bool canBeUnset = o.default_value.is_null();
        QWidget* w = nullptr;
        QString hint = QString::fromStdString(o.description);
        if (o.kind == OptionKind::Bool && !canBeUnset) {
            w = new QCheckBox(container);
        } else if (o.kind == OptionKind::Bool || o.kind == OptionKind::Enum) {
            auto* combo = new QComboBox(container);
            if (canBeUnset) combo->addItem(QStringLiteral("(auto)"));
            if (o.kind == OptionKind::Bool) {
                combo->addItem(QStringLiteral("Yes"), true);
                combo->addItem(QStringLiteral("No"), false);
            }
            for (const auto& ch : o.enum_choices) {
                combo->addItem(QString::fromStdString(ch), QString::fromStdString(ch));
            }
            w = combo;
        } else if (o.kind == OptionKind::Int && !canBeUnset) {
            auto* sb = new QSpinBox(container);
            constexpr double kMin = std::numeric_limits<int>::min();
            constexpr double kMax = std::numeric_limits<int>::max();
            sb->setRange(o.has_bounds ? static_cast<int>(std::clamp(std::ceil(o.min_val), kMin, kMax)) : -1000000000,
                         o.has_bounds ? static_cast<int>(std::clamp(std::floor(o.max_val), kMin, kMax)) : 1000000000);
            w = sb;
        } else if (is_program_text(o)) {
            auto* te = new QPlainTextEdit(container);
            te->setFont(QFontDatabase::systemFont(QFontDatabase::FixedFont));
            te->setLineWrapMode(QPlainTextEdit::NoWrap);
            te->setMinimumHeight(220);
            leaveWithCtrlTab(*te);
            hint += (hint.isEmpty() ? QString() : QStringLiteral("\n")) + QStringLiteral("Ctrl+Tab leaves this field.");
            connect(te, &QPlainTextEdit::textChanged, te, [te]() { te->setStyleSheet(QString()); });
            w = te;
        } else {
            auto* le = new QLineEdit(container);
            if (o.kind != OptionKind::String) {
                le->setPlaceholderText(canBeUnset
                    ? (o.required ? QStringLiteral("required") : QStringLiteral("auto"))
                    : QStringLiteral("default"));
            }
            connect(le, &QLineEdit::textChanged, le, [le]() { le->setStyleSheet(QString()); });
            w = le;
        }
        if (o.has_bounds) {
            if (!hint.isEmpty()) hint += QLatin1Char('\n');
            hint += QStringLiteral("Allowed: %1 to %2").arg(number_text(o.min_val), number_text(o.max_val));
        }
        w->setToolTip(hint);
        w->setObjectName(QString::fromStdString(o.key));
        widgets_[o.key] = w;
        form->addRow(QString::fromStdString(o.label) +
                         (o.required ? QStringLiteral(" *") : QString()), w);
        write(o, o.default_value);
        if (const json v = find_option(initial, o.key); !v.is_null()) write(o, v);
    }

    scroll->setWidget(container);
    layout->addWidget(scroll, 1);

    error_ = make_error_label(this);
    layout->addWidget(error_);

    auto* buttons = new QDialogButtonBox(QDialogButtonBox::Ok | QDialogButtonBox::Cancel, this);
    auto* reset = buttons->addButton(QStringLiteral("Reset to Defaults"), QDialogButtonBox::ResetRole);
    connect(reset, &QPushButton::clicked, this, &ProcedureOptionsDialog::resetToDefaults);
    connect(buttons, &QDialogButtonBox::accepted, this, &ProcedureOptionsDialog::accept);
    connect(buttons, &QDialogButtonBox::rejected, this, &QDialog::reject);
    layout->addWidget(buttons);
}

void ProcedureOptionsDialog::write(const OptionSpec& o, const json& v) {
    QWidget* w = widgets_.at(o.key);
    const QString text = v.is_string() ? QString::fromStdString(v.get<std::string>())
        : v.is_number()                ? number_text(v.get<double>())
        : v.is_boolean()               ? (v.get<bool>() ? QStringLiteral("true") : QStringLiteral("false"))
                                       : QString();
    const bool truth = v.is_boolean() ? v.get<bool>()
        : v.is_number()               ? v.get<double>() != 0.0
                                      : text.compare(QStringLiteral("true"), Qt::CaseInsensitive) == 0;
    if (auto* cb = qobject_cast<QCheckBox*>(w)) {
        cb->setChecked(truth);
    } else if (auto* sb = qobject_cast<QSpinBox*>(w)) {
        if (const auto d = parseNumber(text)) {
            sb->setValue(static_cast<int>(std::clamp(*d, double{std::numeric_limits<int>::min()},
                                                     double{std::numeric_limits<int>::max()})));
        }
    } else if (auto* combo = qobject_cast<QComboBox*>(w)) {
        int idx = -1;
        if (v.is_null()) {
            idx = 0;
        } else if (o.kind == OptionKind::Bool) {
            idx = combo->findData(truth);
        } else {
            idx = combo->findText(text, Qt::MatchFixedString);
        }
        if (idx >= 0) combo->setCurrentIndex(idx);
    } else if (auto* le = qobject_cast<QLineEdit*>(w)) {
        le->setText(text);
    } else if (auto* te = qobject_cast<QPlainTextEdit*>(w)) {
        te->setPlainText(text);
    }
}

ProcedureOptionsDialog::Value ProcedureOptionsDialog::read(const OptionSpec& o) const {
    QWidget* w = widgets_.at(o.key);
    if (const auto* cb = qobject_cast<QCheckBox*>(w)) return {cb->isChecked(), {}};
    if (const auto* sb = qobject_cast<QSpinBox*>(w)) return {sb->value(), {}};
    if (const auto* combo = qobject_cast<QComboBox*>(w)) {
        const QVariant d = combo->currentData();
        if (!d.isValid()) return {};
        if (o.kind == OptionKind::Bool) return {d.toBool(), {}};
        return {d.toString().toStdString(), {}};
    }
    const auto* te = qobject_cast<QPlainTextEdit*>(w);
    const QString text = te ? te->toPlainText() : qobject_cast<QLineEdit*>(w)->text();
    if (o.kind == OptionKind::String) {
        if (text.isEmpty() && o.default_value.is_null()) return {};
        return {text.toStdString(), {}};
    }
    if (text.trimmed().isEmpty()) return {};
    const QString label = QString::fromStdString(o.label);
    const auto v = parseNumber(text);
    if (!v) return {nullptr, QStringLiteral("'%1' needs a number.").arg(label)};
    if (o.has_bounds && (*v < o.min_val || *v > o.max_val)) {
        return {nullptr, QStringLiteral("'%1' must be between %2 and %3.")
                             .arg(label, number_text(o.min_val), number_text(o.max_val))};
    }
    if (o.kind == OptionKind::Int) {
        if (*v != std::floor(*v) || std::abs(*v) > 9.0e15) {
            return {nullptr, QStringLiteral("'%1' needs a whole number.").arg(label)};
        }
        return {static_cast<std::int64_t>(*v), {}};
    }
    return {*v, {}};
}

void ProcedureOptionsDialog::resetToDefaults() {
    for (const auto& o : specs_) write(o, o.default_value);
    show_error(error_, QString());
}

void ProcedureOptionsDialog::accept() {
    for (const auto& o : specs_) {
        const Value v = read(o);
        QString problem = v.error;
        const bool blank = v.value.is_null() || (v.value.is_string() && v.value.get<std::string>().empty());
        if (problem.isEmpty() && o.required && blank && o.default_value.is_null()) {
            problem = QStringLiteral("'%1' is required.").arg(QString::fromStdString(o.label));
        }
        if (!problem.isEmpty()) {
            show_error(error_, problem, widgets_.at(o.key));
            return;
        }
    }
    QDialog::accept();
}

json ProcedureOptionsDialog::optionsJson() const {
    json out = extra_;
    for (const auto& o : specs_) {
        const Value v = read(o);
        if (!v.value.is_null() && !same_value(v.value, o.default_value)) out[o.key] = v.value;
    }
    return out;
}

QStringList ProcedureOptionsDialog::missingRequired(const std::vector<OptionSpec>& specs, const json& options) {
    QStringList out;
    for (const auto& o : specs) {
        if (!o.required || !o.default_value.is_null()) continue;
        const json v = find_option(options, o.key);
        if (v.is_null() || (v.is_string() && v.get<std::string>().empty())) {
            out.push_back(QString::fromStdString(o.label));
        }
    }
    return out;
}

// =============================================================================
//  External code
// =============================================================================
ScriptConsentDialog::ScriptConsentDialog(const QString& language, const QString& code,
                                         const QString& interpreter, QWidget* parent)
    : QDialog(parent) {
    setWindowTitle(QStringLiteral("Run %1 Script?").arg(language));
    resizeToFit(*this, {640, 480});
    auto* layout = new QVBoxLayout(this);
    auto* text = new QLabel(
        QStringLiteral("This %1 script will run on your computer with your rights: it can read, change and "
                       "delete your files and use the network. Run it only if you trust it.\n\nInterpreter: %2")
            .arg(language, interpreter.isEmpty() ? QStringLiteral("the installed %1, found automatically").arg(language)
                                                 : QDir::toNativeSeparators(interpreter)),
        this);
    text->setTextFormat(Qt::PlainText);
    text->setWordWrap(true);
    layout->addWidget(text);

    // Characters that make a text look different from what is executed
    const bool hidden = std::any_of(code.begin(), code.end(), [](QChar c) {
        return c.category() == QChar::Other_Format ||
               (c.category() == QChar::Other_Control && c != QLatin1Char('\n') && c != QLatin1Char('\t') &&
                c != QLatin1Char('\r'));
    });
    if (hidden) {
        auto* warning = new QLabel(QStringLiteral("Careful: the script contains invisible characters and may not "
                                                  "do what it seems to."), this);
        warning->setObjectName(QStringLiteral("hiddenCharacters"));
        warning->setStyleSheet(QStringLiteral("color:#B91C1C; font-weight:600;"));
        warning->setWordWrap(true);
        layout->addWidget(warning);
    }

    auto* view = new QPlainTextEdit(code, this);
    view->setObjectName(QStringLiteral("scriptText"));
    view->setReadOnly(true);
    view->setFont(QFontDatabase::systemFont(QFontDatabase::FixedFont));
    // Wrapped, so that nothing hides beyond the right edge.
    view->setLineWrapMode(QPlainTextEdit::WidgetWidth);
    layout->addWidget(view, 1);

    auto* buttons = new QDialogButtonBox(this);
    auto* run = buttons->addButton(QStringLiteral("Run Script"), QDialogButtonBox::AcceptRole);
    auto* no = buttons->addButton(QStringLiteral("Do Not Run"), QDialogButtonBox::RejectRole);
    run->setAutoDefault(false);
    no->setDefault(true);
    no->setFocus();
    connect(buttons, &QDialogButtonBox::accepted, this, &QDialog::accept);
    connect(buttons, &QDialogButtonBox::rejected, this, &QDialog::reject);
    layout->addWidget(buttons);
}

namespace {

struct Code {
    const st::engine::IProcedure* proc;
    const st::engine::ProcedureRequest* request;
};

[[nodiscard]] bool confirm_code(QWidget* parent, st::app::AppService& app, std::vector<Code> all) {
    auto& rules = app.external_code();
    std::erase_if(all, [&](const Code& c) {
        return st::app::ExternalCodeRules::code_of(*c.proc, *c.request).empty() ||
               rules.for_request(*c.proc, *c.request).allowed;
    });
    if (all.empty()) return true;

    QStringList languages, interpreters, texts;
    for (const auto& c : all) {
        const bool python = c.proc->metadata().id == "PYTHON_EXEC";
        const QString language = python ? QStringLiteral("Python") : QStringLiteral("R");
        const QString path = QString::fromStdString(python ? rules.policy.python_path : rules.policy.r_path);
        const QString code = QString::fromStdString(st::app::ExternalCodeRules::code_of(*c.proc, *c.request));
        if (!languages.contains(language)) {
            languages << language;
            if (!path.isEmpty()) interpreters << path;
        }
        texts << (all.size() == 1 ? code
                                  : QStringLiteral("===== Script %1 of %2, %3 =====\n%4")
                                        .arg(texts.size() + 1).arg(all.size()).arg(language, code));
    }
    ScriptConsentDialog dlg(languages.join(QStringLiteral(" and ")), texts.join(QStringLiteral("\n\n")),
                            interpreters.join(QStringLiteral(", ")), parent);
    if (prompts().exec(dlg) != QDialog::Accepted) return false;
    for (const auto& c : all) rules.approve(*c.proc, *c.request);
    return true;
}

}  // namespace

bool confirmExternalCode(QWidget* parent, st::app::AppService& app, const st::engine::IProcedure& proc,
                         const st::engine::ProcedureRequest& request) {
    return confirm_code(parent, app, {{&proc, &request}});
}

bool confirmExternalCode(
    QWidget* parent, st::app::AppService& app,
    const std::vector<std::pair<std::shared_ptr<st::engine::IProcedure>, st::engine::ProcedureRequest>>& requests) {
    std::vector<Code> all;
    for (const auto& [proc, request] : requests) all.push_back({proc.get(), &request});
    return confirm_code(parent, app, std::move(all));
}

// =============================================================================
//  TablesGraphsDialog
// =============================================================================
TablesGraphsDialog::TablesGraphsDialog(
    const st::engine::ProcedureMetadata& meta,
    const std::vector<st::engine::OutputPaneSpec>& panes,
    const std::vector<std::string>& initialEnabled,
    QWidget* parent,
    bool explicitOutputs)
    : QDialog(parent) {
    setWindowTitle(QStringLiteral("%1 — Tables and Graphs").arg(QString::fromStdString(meta.display_name)));
    resizeToFit(*this, {420, 360});

    auto* layout = new QVBoxLayout(this);
    auto* scroll = new QScrollArea(this);
    scroll->setWidgetResizable(true);
    auto* box = new QWidget(scroll);
    auto* v = new QVBoxLayout(box);

    for (const auto& p : panes) {
        const QString kindTag = (p.kind == st::engine::OutputKind::Plot) ? QStringLiteral("[Plot] ")
            : (p.kind == st::engine::OutputKind::SummaryText ? QStringLiteral("[Text] ") : QStringLiteral("[Table] "));
        auto* cb = new QCheckBox(kindTag + literalLabel(p.title), box);
        const bool checked = (initialEnabled.empty() && !explicitOutputs)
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

    // Wide enough for the longest name, next to the vertical scroll bar.
    ensurePolished();
    const auto m = layout->contentsMargins();
    const int needed = box->sizeHint().width() + scroll->verticalScrollBar()->sizeHint().width() +
                       2 * scroll->frameWidth() + m.left() + m.right();
    resizeToFit(*this, {std::max(420, needed), 360});
}

std::vector<std::string> TablesGraphsDialog::enabledOutputs() const {
    std::vector<std::string> out;
    for (const auto& [k, cb] : checks_) {
        if (cb->isChecked()) out.push_back(k);
    }
    return out;
}

// =============================================================================
//  SaveResultsDialog
// =============================================================================
SaveResultsDialog::SaveResultsDialog(
    const st::engine::ProcedureMetadata& meta,
    const std::vector<st::engine::SaveItemSpec>& items,
    QWidget* parent,
    const st::model::Datasheet* target)
    : QDialog(parent) {
    setWindowTitle(QStringLiteral("%1 — Save Results to DataBook").arg(QString::fromStdString(meta.display_name)));
    resizeToFit(*this, {460, 300});
    if (target) {
        for (const auto& c : target->columns) existing_.push_back(c.name);
    }

    auto* layout = new QVBoxLayout(this);
    auto* scroll = new QScrollArea(this);
    scroll->setWidgetResizable(true);
    auto* box = new QWidget(scroll);
    auto* form = new QFormLayout(box);

    for (const auto& item : items) {
        auto* cb = new QCheckBox(literalLabel(item.label), box);
        cb->setChecked(true);
        auto* le = new QLineEdit(QString::fromStdString(item.default_column_name), box);
        form->addRow(cb, le);
        rows_.push_back({item.key, cb, le});
        connect(cb, &QCheckBox::toggled, le, &QWidget::setEnabled);
        connect(cb, &QCheckBox::toggled, this, [this]() {
            okButton_->setEnabled(std::any_of(rows_.begin(), rows_.end(),
                                              [](const Row& r) { return r.check->isChecked(); }));
        });
        connect(le, &QLineEdit::textChanged, le, [le]() { le->setStyleSheet(QString()); });
    }
    scroll->setWidget(box);
    layout->addWidget(scroll, 1);

    error_ = make_error_label(this);
    layout->addWidget(error_);

    auto* buttons = new QDialogButtonBox(QDialogButtonBox::Ok | QDialogButtonBox::Cancel, this);
    okButton_ = buttons->button(QDialogButtonBox::Ok);
    okButton_->setEnabled(!rows_.empty());
    connect(buttons, &QDialogButtonBox::accepted, this, &SaveResultsDialog::accept);
    connect(buttons, &QDialogButtonBox::rejected, this, &QDialog::reject);
    layout->addWidget(buttons);
}

void SaveResultsDialog::accept() {
    const auto same = st::model::Datasheet::name_eq;
    std::vector<std::string> used;
    QStringList replaced;
    for (const auto& r : rows_) {
        if (!r.check->isChecked()) continue;
        const QString name = r.nameEdit->text().trimmed();
        const std::string n = name.toStdString();
        if (name.isEmpty()) {
            show_error(error_, QStringLiteral("Enter a column name."), r.nameEdit);
            return;
        }
        auto is = [&](const std::string& other) { return same(other, n); };
        if (std::any_of(used.begin(), used.end(), is)) {
            show_error(error_, QStringLiteral("'%1' is used twice.").arg(name), r.nameEdit);
            return;
        }
        used.push_back(n);
        if (std::any_of(existing_.begin(), existing_.end(), is)) replaced.push_back(name);
    }
    if (!replaced.isEmpty() &&
        !prompts().confirm(this, QStringLiteral("Replace Columns"),
                           QStringLiteral("These columns already exist and will be replaced: %1")
                               .arg(replaced.join(QStringLiteral(", "))),
                           QStringLiteral("Replace"))) {
        return;
    }
    QDialog::accept();
}

std::map<std::string, std::string> SaveResultsDialog::selectedMappings() const {
    std::map<std::string, std::string> out;
    for (const auto& r : rows_) {
        if (r.check->isChecked()) out[r.key] = r.nameEdit->text().trimmed().toStdString();
    }
    return out;
}

}  // namespace st::ui
