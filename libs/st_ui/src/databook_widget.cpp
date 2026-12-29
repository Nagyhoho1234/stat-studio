#include "st/ui/databook_widget.hpp"

#include "st/io/tabular_io.hpp"
#include "st/ui/look.hpp"
#include "st/ui/prompts.hpp"

#include <QAction>
#include <QApplication>
#include <QClipboard>
#include <QDateTime>
#include <QDialogButtonBox>
#include <QFile>
#include <QFileInfo>
#include <QFormLayout>
#include <QHeaderView>
#include <QMenu>
#include <QTimeZone>
#include <QToolBar>
#include <QVBoxLayout>

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <set>

namespace st::ui {

namespace {

using st::model::Column;
using st::model::ColumnType;
using st::model::Datasheet;

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

[[nodiscard]] QString date_text(double epoch) {
    if (!(std::abs(epoch) < 2.5e11)) return QString::number(epoch, 'g', 17);
    const auto dt = QDateTime::fromMSecsSinceEpoch(static_cast<qint64>(std::llround(epoch * 1000.0)), QTimeZone::UTC);
    if (dt.time() == QTime(0, 0)) return dt.date().toString(Qt::ISODate);
    return dt.toString(dt.time().msec() == 0 ? QStringLiteral("yyyy-MM-dd HH:mm:ss")
                                             : QStringLiteral("yyyy-MM-dd HH:mm:ss.zzz"));
}

[[nodiscard]] std::optional<double> parse_date(const QString& text) {
    auto dt = QDateTime::fromString(text, Qt::ISODateWithMs);
    if (!dt.isValid()) return std::nullopt;
    if (dt.timeSpec() == Qt::LocalTime) dt.setTimeZone(QTimeZone::UTC);
    return static_cast<double>(dt.toMSecsSinceEpoch()) / 1000.0;
}

// Text for editing and copying: numbers keep every digit.
[[nodiscard]] QString exact_text(const Column& c, std::size_t row) {
    if (c.is_missing(row)) return {};
    switch (c.type) {
        case ColumnType::Numeric:  return QString::number(c.numeric[row], 'g', QLocale::FloatingPointShortest);
        case ColumnType::DateTime: return date_text(c.datetime[row]);
        case ColumnType::Text:     return QString::fromStdString(c.text[row]);
    }
    return {};
}

// Value of `text` for a numeric or date column (NaN when blank); nullopt if it is neither.
[[nodiscard]] std::optional<double> parse_cell(ColumnType type, const QString& text) {
    if (text.isEmpty()) return kNaN;
    return type == ColumnType::DateTime ? parse_date(text) : parseNumber(text);
}

[[nodiscard]] QString mismatch(const QString& text, const Column& c) {
    return (c.type == ColumnType::DateTime
                ? QStringLiteral("'%1' is not a date (yyyy-mm-dd); '%2' is a date column")
                : QStringLiteral("'%1' is not a number; '%2' is a numeric column"))
        .arg(text, QString::fromStdString(c.name));
}

// Rebuild every column and row weight from the given old row numbers.
void take_rows(Datasheet& ds, const std::vector<std::size_t>& rows) {
    const std::size_t n = ds.row_count();
    ds.pad_columns_to_max_rows();
    auto take = [&](auto& v) {
        if (v.size() != n) return;
        std::remove_reference_t<decltype(v)> out;
        out.reserve(rows.size());
        for (const std::size_t r : rows) out.push_back(v[r]);
        v = std::move(out);
    };
    for (auto& c : ds.columns) {
        switch (c.type) {
            case ColumnType::Numeric:  take(c.numeric); break;
            case ColumnType::Text:     take(c.text); break;
            case ColumnType::DateTime: take(c.datetime); break;
        }
    }
    for (auto& w : ds.weights) take(w.w);
}

}  // namespace

// =============================================================================
//  ImportOptionsDialog
// =============================================================================
ImportOptionsDialog::ImportOptionsDialog(const QString& path, bool geoEas, QWidget* parent) : QDialog(parent) {
    setWindowTitle(QStringLiteral("Import %1").arg(QFileInfo(path).fileName()));
    resizeToFit(*this, {620, 380});
    QFile f(path);
    if (f.open(QIODevice::ReadOnly)) {
        head_ = f.read(1 << 16);
        // Half a character at the cut would make UTF-8 look invalid.
        if (!f.atEnd() && !head_.contains('\0')) head_.truncate(head_.lastIndexOf('\n') + 1);
    }
    auto* form = new QFormLayout(this);
    encoding_ = new QComboBox(this);
    encoding_->setObjectName(QStringLiteral("encoding"));
    for (const auto& [label, value] : {std::pair{"Detect automatically", st::io::TextEncoding::Auto},
                                       {"UTF-8", st::io::TextEncoding::Utf8},
                                       {"UTF-16", st::io::TextEncoding::Utf16LE},
                                       {"UTF-16, big endian", st::io::TextEncoding::Utf16BE},
                                       {"Central European (Windows-1250)", st::io::TextEncoding::Windows1250},
                                       {"Western European (Windows-1252)", st::io::TextEncoding::Windows1252}}) {
        encoding_->addItem(QLatin1String(label), static_cast<int>(value));
    }
    form->addRow(QStringLiteral("Encoding:"), encoding_);
    if (!geoEas) {
        separator_ = new QComboBox(this);
        separator_->setObjectName(QStringLiteral("separator"));
        for (const auto& [label, value] : {std::pair{"Detect automatically", 0}, {"Comma", int{','}},
                                           {"Semicolon", int{';'}}, {"Tab", int{'\t'}}}) {
            separator_->addItem(QLatin1String(label), value);
        }
        form->addRow(QStringLiteral("Separator:"), separator_);
    }
    preview_ = new QPlainTextEdit(this);
    preview_->setReadOnly(true);
    preview_->setLineWrapMode(QPlainTextEdit::NoWrap);
    form->addRow(preview_);
    connect(encoding_, &QComboBox::currentIndexChanged, this, &ImportOptionsDialog::refresh);
    auto* buttons = new QDialogButtonBox(QDialogButtonBox::Ok | QDialogButtonBox::Cancel, this);
    connect(buttons, &QDialogButtonBox::accepted, this, &QDialog::accept);
    connect(buttons, &QDialogButtonBox::rejected, this, &QDialog::reject);
    form->addRow(buttons);
    refresh();
}

st::io::ImportOptions ImportOptionsDialog::options() const {
    st::io::ImportOptions o;
    o.encoding = static_cast<st::io::TextEncoding>(encoding_->currentData().toInt());
    if (separator_) o.delimiter = static_cast<char>(separator_->currentData().toInt());
    return o;
}

void ImportOptionsDialog::refresh() {
    const auto text = st::io::decode_text(std::string_view(head_.constData(), static_cast<std::size_t>(head_.size())),
                                          options().encoding);
    if (!text) {
        preview_->setPlainText(QString::fromStdString(text.error().message));
        return;
    }
    preview_->setPlainText(QString::fromStdString(*text).section(QLatin1Char('\n'), 0, 19));
}

// =============================================================================
//  SheetModel
// =============================================================================
SheetModel::SheetModel(st::app::AppService& app, std::size_t sheet, QObject* parent)
    : QAbstractTableModel(parent), app_(app), index_(sheet) {
    refresh();
}

const Datasheet& SheetModel::sheet() const { return app_.session().databook.sheet(index_); }

int SheetModel::rowCount(const QModelIndex& parent) const { return parent.isValid() ? 0 : rows_; }
int SheetModel::columnCount(const QModelIndex& parent) const { return parent.isValid() ? 0 : cols_; }

QVariant SheetModel::data(const QModelIndex& index, int role) const {
    const auto& ds = sheet();
    if (!index.isValid() || static_cast<std::size_t>(index.column()) >= ds.columns.size()) return {};
    const Column& c = ds.columns[static_cast<std::size_t>(index.column())];
    const auto r = static_cast<std::size_t>(index.row());
    if (role == Qt::EditRole) return exact_text(c, r);
    if (role == Qt::DisplayRole) {
        if (c.is_missing(r)) return QString();
        return c.type == ColumnType::DateTime ? date_text(c.datetime[r]) : QString::fromStdString(c.as_string(r));
    }
    if (role == Qt::TextAlignmentRole && c.type != ColumnType::Text) {
        return QVariant::fromValue(Qt::Alignment(Qt::AlignRight | Qt::AlignVCenter));
    }
    return {};
}

QVariant SheetModel::headerData(int section, Qt::Orientation orientation, int role) const {
    if (orientation == Qt::Vertical) return role == Qt::DisplayRole ? QVariant(section + 1) : QVariant();
    const auto& ds = sheet();
    if (section < 0 || static_cast<std::size_t>(section) >= ds.columns.size()) return {};
    const Column& c = ds.columns[static_cast<std::size_t>(section)];
    if (role == Qt::DisplayRole) return QString::fromStdString(c.name);
    if (role == Qt::ToolTipRole) {
        QString t = c.type == ColumnType::Numeric ? QStringLiteral("Numeric")
            : c.type == ColumnType::Text          ? QStringLiteral("Text")
                                                  : QStringLiteral("Date");
        if (!c.units.empty()) t += QStringLiteral(", %1").arg(QString::fromStdString(c.units));
        if (!c.comment.empty()) t += QStringLiteral("\n%1").arg(QString::fromStdString(c.comment));
        return t;
    }
    return {};
}

Qt::ItemFlags SheetModel::flags(const QModelIndex& index) const {
    auto f = QAbstractTableModel::flags(index);
    if (index.isValid() && !sheet().read_only) f |= Qt::ItemIsEditable;
    return f;
}

bool SheetModel::setData(const QModelIndex& index, const QVariant& value, int role) {
    const auto& ds = sheet();
    if (role != Qt::EditRole || !index.isValid() ||
        static_cast<std::size_t>(index.column()) >= ds.columns.size()) {
        return false;
    }
    const auto col = static_cast<std::size_t>(index.column());
    const auto row = static_cast<std::size_t>(index.row());
    const Column& c = ds.columns[col];
    const QString text = c.type == ColumnType::Text ? value.toString() : value.toString().trimmed();
    if (text == exact_text(c, row)) return true;

    double number = kNaN;
    if (c.type != ColumnType::Text) {
        const auto v = parse_cell(c.type, text);
        if (!v) {
            emit rejected(mismatch(text, c));
            return false;
        }
        number = *v;
    }
    const auto res = row < c.size()
        ? app_.set_cell(index_, row, col, number, text.toStdString())
        : app_.apply_sheet_edit(index_, "Edit Cell", [&](Datasheet& s) {
              s.pad_columns_to_max_rows();
              Column& target = s.columns[col];
              if (target.type == ColumnType::Text) target.text[row] = text.toStdString();
              else (target.type == ColumnType::Numeric ? target.numeric : target.datetime)[row] = number;
          });
    if (!res) {
        emit rejected(QString::fromStdString(res.error().message));
        return false;
    }
    emit dataChanged(index, index);
    emit edited();
    return true;
}

void SheetModel::refresh() {
    const auto& ds = sheet();
    constexpr std::size_t kMax = std::numeric_limits<int>::max();
    const int rows = static_cast<int>(std::min(ds.row_count(), kMax));
    const int cols = static_cast<int>(std::min(ds.col_count(), kMax));
    if (rows != rows_ || cols != cols_) {
        beginResetModel();
        rows_ = rows;
        cols_ = cols;
        endResetModel();
    } else if (rows > 0 && cols > 0) {
        // Same shape: keep the selection and scroll position.
        emit dataChanged(index(0, 0), index(rows - 1, cols - 1));
        emit headerDataChanged(Qt::Horizontal, 0, cols - 1);
    }
}

// =============================================================================
//  DataBookWidget
// =============================================================================
DataBookWidget::DataBookWidget(st::app::AppService& app, QWidget* parent)
    : QWidget(parent), app_(app) {
    auto* root = new QVBoxLayout(this);
    root->setContentsMargins(0, 0, 0, 0);
    root->setSpacing(0);

    auto* toolbar = new QToolBar(this);
    toolbar->setMovable(false);
    setupToolbar(toolbar);
    root->addWidget(toolbar);

    tabs_ = new QTabWidget(this);
    tabs_->setTabPosition(QTabWidget::South);
    tabs_->setDocumentMode(true);
    root->addWidget(tabs_, 1);

    for (std::size_t i = 0; i < st::model::DataBook::kMaxSheets; ++i) {
        auto* view = new QTableView(tabs_);
        auto* model = new SheetModel(app_, i, view);
        view->setModel(model);
        view->setAlternatingRowColors(true);
        view->horizontalHeader()->setDefaultSectionSize(110);
        view->verticalHeader()->setDefaultSectionSize(24);
        view->setContextMenuPolicy(Qt::CustomContextMenu);
        views_[i] = view;
        models_[i] = model;
        tabs_->addTab(view, QString());
        updateTabTitle(i);

        connect(view, &QWidget::customContextMenuRequested, this,
                [this, i](const QPoint& p) { showContextMenu(i, p); });
        connect(model, &SheetModel::edited, this, [this, i]() { emit sheetModified(i); });
        connect(model, &SheetModel::rejected, this,
                [this](const QString& m) { emit statusMessage(m + QStringLiteral(". The cell was not changed.")); });
    }

    // Shortcuts of the sheet only; an open cell editor keeps its own.
    auto addKey = [this](const QKeySequence& key, auto slot) {
        auto* act = new QAction(this);
        act->setShortcut(key);
        act->setShortcutContext(Qt::WidgetWithChildrenShortcut);
        connect(act, &QAction::triggered, this, slot);
        addAction(act);
    };
    addKey(QKeySequence::Copy, &DataBookWidget::copySelection);
    addKey(QKeySequence::Paste, &DataBookWidget::paste);
    addKey(QKeySequence::Delete, &DataBookWidget::clearSelection);
    addKey(QKeySequence::Find, &DataBookWidget::onFind);
    addKey(QKeySequence(Qt::Key_F3), &DataBookWidget::findNext);

    connect(tabs_, &QTabWidget::currentChanged, this, [this](int idx) {
        if (idx >= 0) app_.session().databook.set_active_sheet(static_cast<std::size_t>(idx));
    });
    setActiveSheet(app_.session().databook.active_sheet_index());
}

void DataBookWidget::setupToolbar(QWidget* toolbarHost) {
    auto* tb = qobject_cast<QToolBar*>(toolbarHost);
    if (!tb) return;

    auto addBtn = [&](const QString& text, auto slot) {
        auto* act = tb->addAction(text);
        connect(act, &QAction::triggered, this, slot);
    };

    addBtn(QStringLiteral("Load Sample"), &DataBookWidget::onLoadSample);
    addBtn(QStringLiteral("Import CSV"), &DataBookWidget::onImportCsv);
    addBtn(QStringLiteral("Export CSV"), &DataBookWidget::onExportCsv);
    addBtn(QStringLiteral("Import GeoEAS"), &DataBookWidget::onImportGeoEas);
    addBtn(QStringLiteral("Export GeoEAS"), &DataBookWidget::onExportGeoEas);
    tb->addSeparator();
    addBtn(QStringLiteral("Add Column"), &DataBookWidget::onAddColumn);
    addBtn(QStringLiteral("Add Rows"), &DataBookWidget::onAddRows);
    addBtn(QStringLiteral("Transform..."), &DataBookWidget::onTransformColumn);
    addBtn(QStringLiteral("Sort..."), &DataBookWidget::onSortColumn);
    addBtn(QStringLiteral("Find..."), &DataBookWidget::onFind);
    makeKeyboardAccessible(*tb);
}

void DataBookWidget::showContextMenu(std::size_t sheetIndex, const QPoint& pos) {
    QMenu menu(this);
    menu.addAction(QStringLiteral("Copy"), this, &DataBookWidget::copySelection);
    menu.addAction(QStringLiteral("Paste"), this, &DataBookWidget::paste);
    menu.addAction(QStringLiteral("Clear Cells"), this, &DataBookWidget::clearSelection);
    menu.addSeparator();
    menu.addAction(QStringLiteral("Add Column..."), this, &DataBookWidget::onAddColumn);
    menu.addAction(QStringLiteral("Rename Column..."), this, &DataBookWidget::onRenameColumn);
    menu.addAction(QStringLiteral("Delete Columns"), this, &DataBookWidget::onDeleteColumns);
    menu.addSeparator();
    menu.addAction(QStringLiteral("Add Rows..."), this, &DataBookWidget::onAddRows);
    menu.addAction(QStringLiteral("Delete Rows"), this, &DataBookWidget::onDeleteRows);
    menu.exec(views_[sheetIndex]->viewport()->mapToGlobal(pos));
}

std::size_t DataBookWidget::activeSheetIndex() const noexcept {
    const int idx = tabs_ ? tabs_->currentIndex() : 0;
    if (idx < 0) return 0;
    return static_cast<std::size_t>(idx);
}

void DataBookWidget::setActiveSheet(std::size_t sheetIndex) {
    if (sheetIndex < st::model::DataBook::kMaxSheets && tabs_) {
        tabs_->setCurrentIndex(static_cast<int>(sheetIndex));
    }
}

const Datasheet& DataBookWidget::currentSheet() const {
    return app_.session().databook.sheet(activeSheetIndex());
}

void DataBookWidget::refreshAll() {
    for (std::size_t i = 0; i < st::model::DataBook::kMaxSheets; ++i) refreshSheet(i);
    setActiveSheet(app_.session().databook.active_sheet_index());
}

void DataBookWidget::refreshSheet(std::size_t sheetIndex) {
    if (sheetIndex >= st::model::DataBook::kMaxSheets) return;
    models_[sheetIndex]->refresh();
    updateTabTitle(sheetIndex);
}

void DataBookWidget::updateTabTitle(std::size_t sheetIndex) {
    const auto& ds = app_.session().databook.sheet(sheetIndex);
    const char letter = st::model::DataBook::sheet_letter(sheetIndex);
    QString title = QString(QLatin1Char(letter));
    if (!ds.name.empty() && ds.name != std::string(1, letter)) {
        title += QStringLiteral(": %1").arg(QString::fromStdString(ds.name).left(14));
    }
    tabs_->setTabText(static_cast<int>(sheetIndex), literalLabel(title));
}

void DataBookWidget::sheetChanged(std::size_t sheetIndex, const QString& message) {
    refreshSheet(sheetIndex);
    emit sheetModified(sheetIndex);
    if (!message.isEmpty()) emit statusMessage(message);
}

bool DataBookWidget::edit(const std::string& label, const std::function<void(Datasheet&)>& f,
                          const QString& message) {
    const std::size_t idx = activeSheetIndex();
    const auto res = app_.apply_sheet_edit(idx, label, f);
    if (!res) {
        prompts().warn(this, QStringLiteral("Edit Error"), QString::fromStdString(res.error().message));
        return false;
    }
    sheetChanged(idx, message);
    return true;
}

std::vector<int> DataBookWidget::selectedColumns() const {
    std::set<int> cols;
    const auto* sel = views_[activeSheetIndex()]->selectionModel();
    for (const auto& range : sel->selection()) {
        for (int c = range.left(); c <= range.right(); ++c) cols.insert(c);
    }
    if (cols.empty() && sel->currentIndex().isValid()) cols.insert(sel->currentIndex().column());
    return {cols.begin(), cols.end()};
}

std::vector<int> DataBookWidget::selectedRows() const {
    std::set<int> rows;
    const auto* sel = views_[activeSheetIndex()]->selectionModel();
    for (const auto& range : sel->selection()) {
        for (int r = range.top(); r <= range.bottom(); ++r) rows.insert(r);
    }
    if (rows.empty() && sel->currentIndex().isValid()) rows.insert(sel->currentIndex().row());
    return {rows.begin(), rows.end()};
}

bool DataBookWidget::nameIsFree(const QString& name, int exceptColumn) {
    const auto at = currentSheet().column_index(name.toStdString());
    if (!at || static_cast<int>(*at) == exceptColumn) return true;
    prompts().warn(this, QStringLiteral("Column Name"),
                   QStringLiteral("This sheet already has a column named '%1'.").arg(name));
    return false;
}

// ---- Columns and rows -------------------------------------------------------

void DataBookWidget::onAddColumn() {
    const auto entered = prompts().getText(this, QStringLiteral("Add Column"), QStringLiteral("Column name:"),
                                           QStringLiteral("Col_%1").arg(currentSheet().col_count() + 1));
    const QString name = entered.value_or(QString()).trimmed();
    if (name.isEmpty() || !nameIsFree(name)) return;
    const auto type = prompts().getItem(this, QStringLiteral("Add Column"), QStringLiteral("Type:"),
                                        {QStringLiteral("Numeric"), QStringLiteral("Text"), QStringLiteral("Date")});
    if (!type) return;

    const std::string colName = name.toStdString();
    (void)edit("Add Column " + colName, [&](Datasheet& ds) {
        const std::size_t n = ds.row_count() > 0 ? ds.row_count() : 10;
        Column c;
        c.name = colName;
        c.type = *type == QStringLiteral("Text") ? ColumnType::Text
            : *type == QStringLiteral("Date")    ? ColumnType::DateTime
                                                 : ColumnType::Numeric;
        c.resize(n);
        ds.add_column(std::move(c));
        ds.pad_columns_to_max_rows();
    });
}

void DataBookWidget::onRenameColumn() {
    const auto cols = selectedColumns();
    if (cols.empty() || static_cast<std::size_t>(cols.front()) >= currentSheet().columns.size()) return;
    const auto c = static_cast<std::size_t>(cols.front());
    const QString old = QString::fromStdString(currentSheet().columns[c].name);
    const auto entered = prompts().getText(this, QStringLiteral("Rename Column"), QStringLiteral("New name:"), old);
    const QString name = entered.value_or(QString()).trimmed();
    if (name.isEmpty() || name == old || !nameIsFree(name, cols.front())) return;
    (void)edit("Rename Column " + old.toStdString(),
               [&](Datasheet& ds) { ds.columns[c].name = name.toStdString(); });
}

void DataBookWidget::onDeleteColumns() {
    const auto cols = selectedColumns();
    if (cols.empty() || static_cast<std::size_t>(cols.back()) >= currentSheet().columns.size()) return;
    (void)edit(cols.size() == 1 ? "Delete Column" : "Delete Columns", [&](Datasheet& ds) {
        for (auto it = cols.rbegin(); it != cols.rend(); ++it) ds.columns.erase(ds.columns.begin() + *it);
    }, QStringLiteral("Deleted %1 column(s)").arg(cols.size()));
}

void DataBookWidget::onAddRows() {
    if (currentSheet().columns.empty()) {
        prompts().info(this, QStringLiteral("Add Rows"), QStringLiteral("Add a column first."));
        return;
    }
    const auto entered = prompts().getText(this, QStringLiteral("Add Rows"),
                                           QStringLiteral("Number of rows to add at the end:"), QStringLiteral("10"));
    if (!entered) return;
    bool ok = false;
    const int n = entered->trimmed().toInt(&ok);
    if (!ok || n < 1 || n > 1000000) {
        prompts().warn(this, QStringLiteral("Add Rows"), QStringLiteral("Enter a whole number from 1 to 1000000."));
        return;
    }
    (void)edit("Add Rows", [&](Datasheet& ds) {
        const std::size_t old = ds.row_count();
        const std::size_t total = old + static_cast<std::size_t>(n);
        for (auto& c : ds.columns) c.resize(total);
        for (auto& w : ds.weights) {
            if (w.w.size() == old) w.w.resize(total, 0.0);
        }
    });
}

void DataBookWidget::onDeleteRows() {
    const auto rows = selectedRows();
    if (rows.empty()) return;
    (void)edit("Delete Rows", [&](Datasheet& ds) {
        std::vector<std::size_t> keep;
        for (std::size_t r = 0; r < ds.row_count(); ++r) {
            if (!std::binary_search(rows.begin(), rows.end(), static_cast<int>(r))) keep.push_back(r);
        }
        take_rows(ds, keep);
    }, QStringLiteral("Deleted %1 row(s)").arg(rows.size()));
}

void DataBookWidget::onTransformColumn() {
    const QString title = QStringLiteral("Expression Transform");
    const auto name = prompts().getText(this, title, QStringLiteral("Target column name:"),
                                        QStringLiteral("Transformed"));
    if (!name || name->trimmed().isEmpty()) return;
    const QString colName = name->trimmed();
    if (currentSheet().column_index(colName.toStdString()) &&
        !prompts().confirm(this, title, QStringLiteral("Column '%1' exists. Replace its values?").arg(colName),
                           QStringLiteral("Replace"))) {
        return;
    }
    const auto expr = prompts().getText(this, title,
                                        QStringLiteral("Expression (e.g. LOG(Temperature) or (MPG-20)/5):"), QString());
    if (!expr || expr->trimmed().isEmpty()) return;

    const std::size_t idx = activeSheetIndex();
    const auto res = app_.add_computed_column(colName.toStdString(), expr->trimmed().toStdString(), idx);
    if (!res) {
        prompts().warn(this, QStringLiteral("Transform Error"), QString::fromStdString(res.error().message));
        return;
    }
    sheetChanged(idx, QStringLiteral("Created column '%1'").arg(QString::fromStdString(*res)));
}

void DataBookWidget::onSortColumn() {
    const auto& ds = currentSheet();
    if (ds.columns.empty() || ds.row_count() < 2) return;

    const QString title = QStringLiteral("Sort Sheet");
    QStringList names;
    for (const auto& c : ds.columns) names.push_back(QString::fromStdString(c.name));
    const auto name = prompts().getItem(this, title, QStringLiteral("Sort by column:"), names);
    if (!name) return;
    const QString kDescending = QStringLiteral("Descending");
    const auto order = prompts().getItem(this, title, QStringLiteral("Order:"),
                                         {QStringLiteral("Ascending"), kDescending});
    const auto key = ds.column_index(name->toStdString());
    if (!order || !key) return;
    const bool descending = *order == kDescending;

    (void)edit("Sort by " + name->toStdString(), [&](Datasheet& s) {
        const Column& k = s.columns[*key];
        std::vector<std::size_t> perm(s.row_count());
        std::iota(perm.begin(), perm.end(), std::size_t{0});
        std::stable_sort(perm.begin(), perm.end(), [&](std::size_t a, std::size_t b) {
            const bool ma = k.is_missing(a);
            const bool mb = k.is_missing(b);
            if (ma || mb) return !ma && mb;  // missing values last in both orders
            if (descending) std::swap(a, b);
            if (k.type == ColumnType::Text) return k.text[a] < k.text[b];
            return k.as_double(a) < k.as_double(b);
        });
        take_rows(s, perm);
    }, QStringLiteral("Sorted sheet by '%1'").arg(*name));
}

// ---- Clipboard, clearing, find ------------------------------------------------

void DataBookWidget::copySelection() {
    const auto rows = selectedRows();
    const auto cols = selectedColumns();
    const auto& ds = currentSheet();
    if (rows.empty() || cols.empty() || static_cast<std::size_t>(cols.back()) >= ds.columns.size()) return;
    const auto* sel = views_[activeSheetIndex()]->selectionModel();
    const bool single = sel->selection().isEmpty();
    QString out;
    for (const int r : rows) {
        for (std::size_t k = 0; k < cols.size(); ++k) {
            if (k > 0) out += QLatin1Char('\t');
            if (!single && !sel->isSelected(models_[activeSheetIndex()]->index(r, cols[k]))) continue;
            QString cell = exact_text(ds.columns[static_cast<std::size_t>(cols[k])], static_cast<std::size_t>(r));
            out += cell.replace(QLatin1Char('\t'), QLatin1Char(' ')).replace(QLatin1Char('\n'), QLatin1Char(' '));
        }
        out += QLatin1Char('\n');
    }
    QApplication::clipboard()->setText(out);
}

void DataBookWidget::paste() {
    QString text = QApplication::clipboard()->text();
    text.replace(QStringLiteral("\r\n"), QStringLiteral("\n")).replace(QLatin1Char('\r'), QLatin1Char('\n'));
    if (text.endsWith(QLatin1Char('\n'))) text.chop(1);
    if (text.isEmpty()) return;
    const std::size_t idx = activeSheetIndex();
    const auto& ds = currentSheet();
    const QString title = QStringLiteral("Paste");

    if (ds.columns.empty()) {
        // An empty sheet takes the whole table; the first line holds the names
        // unless all of it is numbers.
        const QString first = text.section(QLatin1Char('\n'), 0, 0);
        const QChar sep = first.contains(QLatin1Char('\t')) ? QLatin1Char('\t') : QChar();
        const QStringList cells = sep.isNull() ? QStringList{first} : first.split(sep);
        if (std::all_of(cells.begin(), cells.end(), [](const QString& c) { return parseNumber(c).has_value(); })) {
            QStringList names;
            for (int i = 1; i <= cells.size(); ++i) names.push_back(QStringLiteral("Col_%1").arg(i));
            text.prepend(names.join(sep.isNull() ? QLatin1Char('\t') : sep) + QLatin1Char('\n'));
        }
        const std::string name(1, st::model::DataBook::sheet_letter(idx));
        auto parsed = st::io::parse_delimited_text(text.toStdString(), name, sep.isNull() ? '\0' : '\t');
        if (!parsed) {
            prompts().warn(this, title, QString::fromStdString(parsed.error().message));
            return;
        }
        (void)edit("Paste", [&](Datasheet& s) { s.columns = std::move(parsed->columns); });
        return;
    }

    std::vector<QStringList> block;
    qsizetype width = 0;
    for (const auto& line : text.split(QLatin1Char('\n'))) {
        block.push_back(line.split(QLatin1Char('\t')));
        width = std::max(width, block.back().size());
    }
    const auto rows = selectedRows();
    const auto cols = selectedColumns();
    const std::size_t r0 = rows.empty() ? 0 : static_cast<std::size_t>(rows.front());
    const std::size_t c0 = cols.empty() ? 0 : static_cast<std::size_t>(cols.front());
    const std::size_t nCols = ds.columns.size();
    auto cell = [&](std::size_t r, std::size_t c) {
        const auto& line = block[r];
        const auto k = static_cast<qsizetype>(c);
        return k < line.size() ? line[k].trimmed() : QString();
    };

    // Check everything first: a paste is applied as a whole or not at all.
    std::vector<ColumnType> types;
    for (std::size_t c = 0; c < static_cast<std::size_t>(width); ++c) {
        const bool exists = c0 + c < nCols;
        ColumnType type = exists ? ds.columns[c0 + c].type : ColumnType::Numeric;
        for (std::size_t r = 0; r < block.size() && type != ColumnType::Text; ++r) {
            if (parse_cell(type, cell(r, c))) continue;
            if (!exists) {
                type = ColumnType::Text;
                break;
            }
            prompts().warn(this, title, QStringLiteral("Nothing was pasted: %1 (row %2).")
                                            .arg(mismatch(cell(r, c), ds.columns[c0 + c])).arg(r0 + r + 1));
            return;
        }
        types.push_back(type);
    }

    (void)edit("Paste", [&](Datasheet& s) {
        const std::size_t old = s.row_count();
        const std::size_t total = std::max(old, r0 + block.size());
        for (std::size_t c = nCols; c < c0 + types.size(); ++c) {
            Column added;
            added.type = types[c - c0];
            std::size_t k = c + 1;
            do {
                added.name = "Col_" + std::to_string(k++);
            } while (s.column_index(added.name));
            s.columns.push_back(std::move(added));
        }
        for (auto& c : s.columns) c.resize(total);
        for (auto& w : s.weights) {
            if (w.w.size() == old) w.w.resize(total, 0.0);
        }
        for (std::size_t c = 0; c < types.size(); ++c) {
            Column& target = s.columns[c0 + c];
            for (std::size_t r = 0; r < block.size(); ++r) {
                const QString t = cell(r, c);
                if (target.type == ColumnType::Text) target.text[r0 + r] = t.toStdString();
                else (target.type == ColumnType::Numeric ? target.numeric : target.datetime)[r0 + r] =
                         parse_cell(target.type, t).value_or(kNaN);
            }
        }
    }, QStringLiteral("Pasted %1 row(s) x %2 column(s)").arg(block.size()).arg(width));
}

void DataBookWidget::clearSelection() {
    const std::size_t idx = activeSheetIndex();
    const auto cells = views_[idx]->selectionModel()->selectedIndexes();
    if (cells.isEmpty()) return;
    (void)edit("Clear Cells", [&](Datasheet& ds) {
        for (const auto& i : cells) {
            Column& c = ds.columns.at(static_cast<std::size_t>(i.column()));
            const auto r = static_cast<std::size_t>(i.row());
            if (r >= c.size()) continue;
            if (c.type == ColumnType::Text) c.text[r].clear();
            else (c.type == ColumnType::Numeric ? c.numeric : c.datetime)[r] = kNaN;
        }
    });
}

void DataBookWidget::onFind() {
    const auto text = prompts().getText(this, QStringLiteral("Find"), QStringLiteral("Find in this sheet:"), findText_);
    if (!text || text->isEmpty()) return;
    findText_ = *text;
    findNext();
}

void DataBookWidget::findNext() {
    if (findText_.isEmpty()) {
        onFind();
        return;
    }
    auto* view = views_[activeSheetIndex()];
    const auto* model = view->model();
    const qint64 cols = model->columnCount();
    const qint64 total = cols * model->rowCount();
    const auto cur = view->currentIndex();
    const qint64 start = cur.isValid() ? cur.row() * cols + cur.column() + 1 : 0;
    for (qint64 k = 0; k < total; ++k) {
        const qint64 at = (start + k) % total;
        const auto i = model->index(static_cast<int>(at / cols), static_cast<int>(at % cols));
        if (i.data(Qt::DisplayRole).toString().contains(findText_, Qt::CaseInsensitive)) {
            view->setCurrentIndex(i);
            view->scrollTo(i);
            return;
        }
    }
    emit statusMessage(QStringLiteral("'%1' was not found").arg(findText_));
}

// ---- Files ------------------------------------------------------------------

bool DataBookWidget::confirmReplace() {
    const auto& ds = currentSheet();
    if (ds.columns.empty()) return true;
    return prompts().confirm(this, QStringLiteral("Replace Sheet"),
                             QStringLiteral("Sheet %1 already holds data (%2 rows, %3 columns). Replace it? "
                                            "Undo brings it back.")
                                 .arg(QLatin1Char(st::model::DataBook::sheet_letter(activeSheetIndex())))
                                 .arg(ds.row_count())
                                 .arg(ds.col_count()),
                             QStringLiteral("Replace"));
}

bool DataBookWidget::afterImport(const st::core::Result<void>& res, const QString& message) {
    if (!res) {
        prompts().warn(this, QStringLiteral("Import Error"), QString::fromStdString(res.error().message));
        return false;
    }
    sheetChanged(activeSheetIndex(), message);
    return true;
}

bool DataBookWidget::loadSample(const QString& name) {
    if (!confirmReplace()) return false;
    return afterImport(app_.load_sample(name.toStdString(), activeSheetIndex()),
                       QStringLiteral("Loaded sample dataset '%1'").arg(name));
}

bool DataBookWidget::importFile(const QString& path) {
    if (path.isEmpty() || !confirmReplace()) return false;
    const QString ext = QFileInfo(path).suffix().toLower();
    if (ext == QStringLiteral("gwcol")) {
        return afterImport(app_.import_gwcol(toPath(path), activeSheetIndex()), QStringLiteral("Imported %1").arg(path));
    }
    return importText(path, ext == QStringLiteral("dat") || ext == QStringLiteral("gslib") || ext == QStringLiteral("geoeas"),
                      {});
}

bool DataBookWidget::importText(const QString& path, bool geoEas, st::io::ImportOptions options) {
    std::vector<std::string> notes;
    options.notes = &notes;
    const auto res = geoEas ? app_.import_geoeas(toPath(path), options, activeSheetIndex())
                            : app_.import_csv(toPath(path), options, activeSheetIndex());
    if (!afterImport(res, QStringLiteral("Imported %1").arg(path))) return false;
    if (!notes.empty()) {
        QStringList lines;
        for (const auto& n : notes) lines << QString::fromStdString(n);
        prompts().info(this, QStringLiteral("Import"), lines.join(QLatin1Char('\n')));
    }
    return true;
}

void DataBookWidget::askAndImport(const QString& path, bool geoEas) {
    if (path.isEmpty()) return;
    ImportOptionsDialog dlg(path, geoEas, this);
    if (prompts().exec(dlg) != QDialog::Accepted || !confirmReplace()) return;
    (void)importText(path, geoEas, dlg.options());
}

void DataBookWidget::exportTo(const QString& title, const QString& filter, const QString& extension,
                              const std::function<st::core::Result<void>(const QString&, std::size_t)>& write) {
    const QString path = withExtension(prompts().saveFile(this, title, filter), extension);
    if (path.isEmpty()) return;
    const auto res = write(path, activeSheetIndex());
    if (!res) {
        prompts().warn(this, QStringLiteral("Export Error"), QString::fromStdString(res.error().message));
        return;
    }
    emit statusMessage(QStringLiteral("Exported %1").arg(path));
}

void DataBookWidget::onLoadSample() {
    QStringList names;
    for (const auto& s : st::app::AppService::list_samples()) names.push_back(QString::fromStdString(s.name));
    const auto chosen = prompts().getItem(this, QStringLiteral("Load Sample Dataset"),
                                          QStringLiteral("Dataset:"), names);
    if (chosen) (void)loadSample(*chosen);
}

void DataBookWidget::onImportCsv() {
    askAndImport(prompts().openFile(this, QStringLiteral("Import CSV/TSV"),
                                    QStringLiteral("Delimited Text (*.csv *.tsv *.txt);;All Files (*.*)")), false);
}

void DataBookWidget::onExportCsv() {
    exportTo(QStringLiteral("Export CSV"), QStringLiteral("CSV Files (*.csv);;All Files (*.*)"),
             QStringLiteral(".csv"),
             [this](const QString& p, std::size_t i) { return app_.export_csv(toPath(p), ',', i); });
}

void DataBookWidget::onImportGeoEas() {
    // The chosen reader applies whatever the file is called.
    askAndImport(prompts().openFile(this, QStringLiteral("Import GeoEAS (.dat)"),
                                    QStringLiteral("GeoEAS Files (*.dat *.gslib *.geoeas);;All Files (*.*)")), true);
}

void DataBookWidget::onExportGeoEas() {
    exportTo(QStringLiteral("Export GeoEAS (.dat)"), QStringLiteral("GeoEAS Files (*.dat);;All Files (*.*)"),
             QStringLiteral(".dat"),
             [this](const QString& p, std::size_t i) { return app_.export_geoeas(toPath(p), {}, i); });
}

void DataBookWidget::onImportGwcol() {
    const QString path = prompts().openFile(this, QStringLiteral("Import GeostatWorkbench Columns (.gwcol)"),
                                            QStringLiteral("GeostatWorkbench Columns (*.gwcol);;All Files (*.*)"));
    if (path.isEmpty() || !confirmReplace()) return;
    (void)afterImport(app_.import_gwcol(toPath(path), activeSheetIndex()), QStringLiteral("Imported %1").arg(path));
}

void DataBookWidget::onExportGwcol() {
    exportTo(QStringLiteral("Export GeostatWorkbench Columns (.gwcol)"),
             QStringLiteral("GeostatWorkbench Columns (*.gwcol);;All Files (*.*)"), QStringLiteral(".gwcol"),
             [this](const QString& p, std::size_t i) {
                 std::vector<std::string> leftOut;
                 auto res = app_.export_gwcol(toPath(p), i, &leftOut);
                 if (res && !leftOut.empty()) {
                     QStringList names;
                     for (const auto& n : leftOut) names << QString::fromStdString(n);
                     prompts().info(this, QStringLiteral("Export"),
                                    QStringLiteral("The file can hold numbers only. Left out: %1")
                                        .arg(names.join(QStringLiteral(", "))));
                 }
                 return res;
             });
}

}  // namespace st::ui
