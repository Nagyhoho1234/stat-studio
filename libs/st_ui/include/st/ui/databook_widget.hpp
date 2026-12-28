#pragma once
// =============================================================================
//  st/ui/databook_widget.hpp — Tabbed 26-sheet spreadsheet editor (A..Z)
// =============================================================================

#include "st/app/app_service.hpp"

#include <QTableWidget>
#include <QTabWidget>
#include <QWidget>

#include <array>
#include <cstddef>

namespace st::ui {

class DataBookWidget : public QWidget {
    Q_OBJECT
public:
    explicit DataBookWidget(st::app::AppService& app, QWidget* parent = nullptr);

    void refreshAll();
    void refreshSheet(std::size_t sheetIndex);
    void setActiveSheet(std::size_t sheetIndex);
    [[nodiscard]] std::size_t activeSheetIndex() const noexcept;

signals:
    void sheetModified(std::size_t sheetIndex);
    void statusMessage(const QString& msg);

private slots:
    void onTabChanged(int idx);
    void onCellChanged(std::size_t sheetIndex, int row, int col);
    void onAddColumn();
    void onTransformColumn();
    void onSortColumn();
    void onLoadSample();
    void onImportCsv();
    void onExportCsv();
    void onImportGeoEas();
    void onExportGeoEas();

private:
    void setupToolbar(QWidget* toolbarHost);
    void ensureSheetTable(std::size_t sheetIndex);
    void syncTableFromSheet(std::size_t sheetIndex);

    st::app::AppService& app_;
    QTabWidget* tabs_{nullptr};
    std::array<QTableWidget*, st::model::DataBook::kMaxSheets> tables_{};
    bool updating_{false};
};

}  // namespace st::ui
