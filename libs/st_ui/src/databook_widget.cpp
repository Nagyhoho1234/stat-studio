#include "st/ui/databook_widget.hpp"

#include <QAction>
#include <QComboBox>
#include <QFileDialog>
#include <QHBoxLayout>
#include <QHeaderView>
#include <QInputDialog>
#include <QLabel>
#include <QLineEdit>
#include <QMessageBox>
#include <QPushButton>
#include <QToolBar>
#include <QVBoxLayout>

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <vector>

namespace st::ui {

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
        const char letter = st::model::DataBook::sheet_letter(i);
        auto* tbl = new QTableWidget(0, 0, tabs_);
        tbl->setAlternatingRowColors(true);
        tbl->horizontalHeader()->setDefaultSectionSize(110);
        tbl->verticalHeader()->setDefaultSectionSize(24);
        tables_[i] = tbl;
        tabs_->addTab(tbl, QString(QChar(letter)));

        connect(tbl, &QTableWidget::cellChanged, this,
                [this, i](int r, int c) { onCellChanged(i, r, c); });
    }

    connect(tabs_, &QTabWidget::currentChanged, this, &DataBookWidget::onTabChanged);
    refreshAll();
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
    addBtn(QStringLiteral("Transform..."), &DataBookWidget::onTransformColumn);
    addBtn(QStringLiteral("Sort..."), &DataBookWidget::onSortColumn);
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

void DataBookWidget::refreshAll() {
    for (std::size_t i = 0; i < st::model::DataBook::kMaxSheets; ++i) {
        syncTableFromSheet(i);
    }
    const auto active = app_.session().databook.active_sheet_index();
    setActiveSheet(active);
}

void DataBookWidget::refreshSheet(std::size_t sheetIndex) {
    if (sheetIndex < st::model::DataBook::kMaxSheets) {
        syncTableFromSheet(sheetIndex);
    }
}

void DataBookWidget::ensureSheetTable(std::size_t /*sheetIndex*/) {}

void DataBookWidget::syncTableFromSheet(std::size_t sheetIndex) {
    auto* tbl = tables_[sheetIndex];
    if (!tbl) return;

    const auto& ds = app_.session().databook.sheet(sheetIndex);
    const int nRows = static_cast<int>(ds.row_count());
    const int nCols = static_cast<int>(ds.col_count());

    const char letter = st::model::DataBook::sheet_letter(sheetIndex);
    QString tabTitle = QString(QChar(letter));
    if (!ds.name.empty() && ds.name != std::string(1, letter)) {
        tabTitle += QStringLiteral(": %1").arg(QString::fromStdString(ds.name).left(14));
    }
    tabs_->setTabText(static_cast<int>(sheetIndex), tabTitle);

    updating_ = true;
    tbl->blockSignals(true);
    tbl->setRowCount(std::max(0, nRows));
    tbl->setColumnCount(std::max(0, nCols));

    QStringList headers;
    headers.reserve(nCols);
    for (int c = 0; c < nCols; ++c) {
        const auto& col = ds.columns[static_cast<std::size_t>(c)];
        headers.push_back(QString::fromStdString(col.name));
    }
    tbl->setHorizontalHeaderLabels(headers);

    for (int c = 0; c < nCols; ++c) {
        const auto& col = ds.columns[static_cast<std::size_t>(c)];
        for (int r = 0; r < nRows; ++r) {
            const auto ur = static_cast<std::size_t>(r);
            QString text;
            if (ur < col.size() && !col.is_missing(ur)) {
                text = QString::fromStdString(col.as_string(ur));
            }
            auto* item = tbl->item(r, c);
            if (!item) {
                item = new QTableWidgetItem(text);
                if (col.type == st::model::ColumnType::Numeric) {
                    item->setTextAlignment(Qt::AlignRight | Qt::AlignVCenter);
                }
                tbl->setItem(r, c, item);
            } else {
                item->setText(text);
            }
        }
    }

    tbl->blockSignals(false);
    updating_ = false;
}

void DataBookWidget::onTabChanged(int idx) {
    if (idx >= 0 && static_cast<std::size_t>(idx) < st::model::DataBook::kMaxSheets) {
        app_.session().databook.set_active_sheet(static_cast<std::size_t>(idx));
    }
}

void DataBookWidget::onCellChanged(std::size_t sheetIndex, int row, int col) {
    if (updating_) return;
    if (row < 0 || col < 0) return;
    const auto& curDs = app_.session().databook.sheet(sheetIndex);
    if (static_cast<std::size_t>(col) >= curDs.columns.size()) return;

    auto* item = tables_[sheetIndex]->item(row, col);
    const QString text = item ? item->text().trimmed() : QString();

    auto res = app_.apply_sheet_edit(
        sheetIndex, "Edit Cell",
        [row, col, text](st::model::Datasheet& ds) {
            if (static_cast<std::size_t>(col) >= ds.columns.size()) return;
            auto& column = ds.columns[static_cast<std::size_t>(col)];
            const auto ur = static_cast<std::size_t>(row);
            if (ur >= column.size()) {
                column.resize(ur + 1);
            }
            if (column.type == st::model::ColumnType::Numeric ||
                column.type == st::model::ColumnType::DateTime) {
                auto& vec = (column.type == st::model::ColumnType::Numeric) ? column.numeric : column.datetime;
                if (text.isEmpty()) {
                    vec[ur] = std::numeric_limits<double>::quiet_NaN();
                } else {
                    bool ok = false;
                    const double val = text.toDouble(&ok);
                    vec[ur] = ok ? val : std::numeric_limits<double>::quiet_NaN();
                }
            } else {
                column.text[ur] = text.toStdString();
            }
            ds.pad_columns_to_max_rows();
        });
    if (res) {
        emit sheetModified(sheetIndex);
    }
}

void DataBookWidget::onAddColumn() {
    bool ok = false;
    const QString name = QInputDialog::getText(this, QStringLiteral("Add Column"),
                                               QStringLiteral("Column name:"), QLineEdit::Normal,
                                               QStringLiteral("Col"), &ok).trimmed();
    if (!ok || name.isEmpty()) return;

    const QStringList types{QStringLiteral("Numeric"), QStringLiteral("Text")};
    const QString type = QInputDialog::getItem(this, QStringLiteral("Add Column"),
                                               QStringLiteral("Type:"), types, 0, false, &ok);
    if (!ok) return;

    const std::size_t idx = activeSheetIndex();
    const bool isText = (type == QStringLiteral("Text"));
    const std::string colName = name.toStdString();

    auto res = app_.apply_sheet_edit(
        idx, "Add Column " + colName,
        [colName, isText](st::model::Datasheet& ds) {
            const std::size_t nRows = std::max<std::size_t>(ds.row_count(), 10);
            if (isText) {
                ds.add_column(st::model::Column::make_text(colName, std::vector<std::string>(nRows)));
            } else {
                ds.add_column(st::model::Column::make_numeric(
                    colName,
                    std::vector<double>(nRows, std::numeric_limits<double>::quiet_NaN())));
            }
            ds.pad_columns_to_max_rows();
        });
    if (res) {
        syncTableFromSheet(idx);
        emit sheetModified(idx);
    }
}

void DataBookWidget::onTransformColumn() {
    bool ok = false;
    const QString colName = QInputDialog::getText(this, QStringLiteral("Expression Transform"),
                                                  QStringLiteral("Target column name:"),
                                                  QLineEdit::Normal, QStringLiteral("Transformed"), &ok).trimmed();
    if (!ok || colName.isEmpty()) return;

    const QString expr = QInputDialog::getText(this, QStringLiteral("Expression Transform"),
                                               QStringLiteral("Expression (e.g. LOG(Temperature) or (MPG-20)/5):"),
                                               QLineEdit::Normal, QString(), &ok).trimmed();
    if (!ok || expr.isEmpty()) return;

    const std::size_t idx = activeSheetIndex();
    auto res = app_.add_computed_column(colName.toStdString(), expr.toStdString(), idx);
    if (!res) {
        QMessageBox::warning(this, QStringLiteral("Transform Error"),
                             QString::fromStdString(res.error().message));
        return;
    }
    syncTableFromSheet(idx);
    emit sheetModified(idx);
    emit statusMessage(QStringLiteral("Created column '%1'").arg(QString::fromStdString(*res)));
}

void DataBookWidget::onSortColumn() {
    const std::size_t idx = activeSheetIndex();
    const auto& curDs = app_.session().databook.sheet(idx);
    if (curDs.columns.empty() || curDs.row_count() < 2) return;

    QStringList names;
    for (const auto& c : curDs.columns) names.push_back(QString::fromStdString(c.name));
    bool ok = false;
    const QString colName = QInputDialog::getItem(this, QStringLiteral("Sort Sheet"),
                                                  QStringLiteral("Sort by column:"), names, 0, false, &ok);
    if (!ok) return;

    const std::string sortColName = colName.toStdString();
    auto res = app_.apply_sheet_edit(
        idx, "Sort by " + sortColName,
        [sortColName](st::model::Datasheet& ds) {
            const auto colIdxOpt = ds.column_index(sortColName);
            if (!colIdxOpt.has_value()) return;
            const auto& keyCol = ds.columns[*colIdxOpt];

            const std::size_t n = ds.row_count();
            std::vector<std::size_t> perm(n);
            std::iota(perm.begin(), perm.end(), 0);

            std::stable_sort(perm.begin(), perm.end(), [&](std::size_t a, std::size_t b) {
                const bool ma = keyCol.is_missing(a);
                const bool mb = keyCol.is_missing(b);
                if (ma != mb) return !ma;
                if (ma && mb) return false;
                if (keyCol.type == st::model::ColumnType::Text) {
                    return keyCol.text[a] < keyCol.text[b];
                }
                return keyCol.as_double(a) < keyCol.as_double(b);
            });

            for (auto& col : ds.columns) {
                if (col.type == st::model::ColumnType::Numeric) {
                    std::vector<double> sorted(n, std::numeric_limits<double>::quiet_NaN());
                    for (std::size_t i = 0; i < n; ++i) {
                        if (perm[i] < col.numeric.size()) sorted[i] = col.numeric[perm[i]];
                    }
                    col.numeric = std::move(sorted);
                } else if (col.type == st::model::ColumnType::DateTime) {
                    std::vector<double> sorted(n, std::numeric_limits<double>::quiet_NaN());
                    for (std::size_t i = 0; i < n; ++i) {
                        if (perm[i] < col.datetime.size()) sorted[i] = col.datetime[perm[i]];
                    }
                    col.datetime = std::move(sorted);
                } else {
                    std::vector<std::string> sorted(n);
                    for (std::size_t i = 0; i < n; ++i) {
                        if (perm[i] < col.text.size()) sorted[i] = std::move(col.text[perm[i]]);
                    }
                    col.text = std::move(sorted);
                }
            }
        });
    if (res) {
        syncTableFromSheet(idx);
        emit sheetModified(idx);
        emit statusMessage(QStringLiteral("Sorted sheet by '%1'").arg(colName));
    }
}

void DataBookWidget::onLoadSample() {
    const auto samples = st::app::AppService::list_samples();
    QStringList names;
    for (const auto& s : samples) names.push_back(QString::fromStdString(s.name));
    bool ok = false;
    const QString chosen = QInputDialog::getItem(this, QStringLiteral("Load Sample Dataset"),
                                                 QStringLiteral("Dataset:"), names, 0, false, &ok);
    if (!ok || chosen.isEmpty()) return;

    const std::size_t idx = activeSheetIndex();
    auto res = app_.load_sample(chosen.toStdString(), idx);
    if (!res) {
        QMessageBox::warning(this, QStringLiteral("Sample Error"),
                             QString::fromStdString(res.error().message));
        return;
    }
    syncTableFromSheet(idx);
    emit sheetModified(idx);
    emit statusMessage(QStringLiteral("Loaded sample dataset '%1'").arg(chosen));
}

void DataBookWidget::onImportCsv() {
    const QString path = QFileDialog::getOpenFileName(
        this, QStringLiteral("Import CSV/TSV"), QString(),
        QStringLiteral("Delimited Text (*.csv *.tsv *.txt);;All Files (*.*)"));
    if (path.isEmpty()) return;

    const std::size_t idx = activeSheetIndex();
    auto res = app_.import_csv(path.toStdString(), 0, idx);
    if (!res) {
        QMessageBox::warning(this, QStringLiteral("Import Error"),
                             QString::fromStdString(res.error().message));
        return;
    }
    syncTableFromSheet(idx);
    emit sheetModified(idx);
    emit statusMessage(QStringLiteral("Imported %1").arg(path));
}

void DataBookWidget::onExportCsv() {
    const QString path = QFileDialog::getSaveFileName(
        this, QStringLiteral("Export CSV"), QString(),
        QStringLiteral("CSV Files (*.csv);;All Files (*.*)"));
    if (path.isEmpty()) return;

    auto res = app_.export_csv(path.toStdString(), ',', activeSheetIndex());
    if (!res) {
        QMessageBox::warning(this, QStringLiteral("Export Error"),
                             QString::fromStdString(res.error().message));
        return;
    }
    emit statusMessage(QStringLiteral("Exported %1").arg(path));
}

void DataBookWidget::onImportGeoEas() {
    const QString path = QFileDialog::getOpenFileName(
        this, QStringLiteral("Import GeoEAS (.dat)"), QString(),
        QStringLiteral("GeoEAS Files (*.dat *.gslib *.geoeas);;All Files (*.*)"));
    if (path.isEmpty()) return;

    const std::size_t idx = activeSheetIndex();
    auto res = app_.import_geoeas(path.toStdString(), idx);
    if (!res) {
        QMessageBox::warning(this, QStringLiteral("Import Error"),
                             QString::fromStdString(res.error().message));
        return;
    }
    syncTableFromSheet(idx);
    emit sheetModified(idx);
    emit statusMessage(QStringLiteral("Imported GeoEAS %1").arg(path));
}

void DataBookWidget::onExportGeoEas() {
    const QString path = QFileDialog::getSaveFileName(
        this, QStringLiteral("Export GeoEAS (.dat)"), QString(),
        QStringLiteral("GeoEAS Files (*.dat);;All Files (*.*)"));
    if (path.isEmpty()) return;

    auto res = app_.export_geoeas(path.toStdString(), {}, activeSheetIndex());
    if (!res) {
        QMessageBox::warning(this, QStringLiteral("Export Error"),
                             QString::fromStdString(res.error().message));
        return;
    }
    emit statusMessage(QStringLiteral("Exported GeoEAS %1").arg(path));
}

}  // namespace st::ui
