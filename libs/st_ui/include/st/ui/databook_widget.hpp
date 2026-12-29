#pragma once
// =============================================================================
//  st/ui/databook_widget.hpp — Tabbed 26-sheet spreadsheet editor (A..Z)
// =============================================================================

#include "st/app/app_service.hpp"
#include "st/io/tabular_io.hpp"

#include <QAbstractTableModel>
#include <QByteArray>
#include <QComboBox>
#include <QDialog>
#include <QPlainTextEdit>
#include <QTabWidget>
#include <QTableView>
#include <QWidget>

#include <array>
#include <cstddef>
#include <functional>
#include <vector>

namespace st::ui {

// One sheet of the DataBook as a table model. Reads the session directly, so
// nothing is copied; edits go through AppService and are undoable.
class SheetModel : public QAbstractTableModel {
    Q_OBJECT
public:
    SheetModel(st::app::AppService& app, std::size_t sheet, QObject* parent = nullptr);

    [[nodiscard]] int rowCount(const QModelIndex& parent = {}) const override;
    [[nodiscard]] int columnCount(const QModelIndex& parent = {}) const override;
    [[nodiscard]] QVariant data(const QModelIndex& index, int role = Qt::DisplayRole) const override;
    [[nodiscard]] QVariant headerData(int section, Qt::Orientation orientation,
                                      int role = Qt::DisplayRole) const override;
    [[nodiscard]] Qt::ItemFlags flags(const QModelIndex& index) const override;
    // False, with rejected() emitted and the cell unchanged, when the text does not
    // fit the column type.
    bool setData(const QModelIndex& index, const QVariant& value, int role = Qt::EditRole) override;

    // Call after the sheet was changed in the session.
    void refresh();

signals:
    void edited();
    void rejected(const QString& message);

private:
    [[nodiscard]] const st::model::Datasheet& sheet() const;

    st::app::AppService& app_;
    std::size_t index_;
    int rows_{0};
    int cols_{0};
};

// Encoding and separator of a text file, with a preview of its first lines.
class ImportOptionsDialog : public QDialog {
    Q_OBJECT
public:
    ImportOptionsDialog(const QString& path, bool geoEas, QWidget* parent = nullptr);
    [[nodiscard]] st::io::ImportOptions options() const;

private:
    void refresh();

    QByteArray head_;
    QComboBox* encoding_{nullptr};
    QComboBox* separator_{nullptr};
    QPlainTextEdit* preview_{nullptr};
};

class DataBookWidget : public QWidget {
    Q_OBJECT
public:
    explicit DataBookWidget(st::app::AppService& app, QWidget* parent = nullptr);

    void refreshAll();
    void refreshSheet(std::size_t sheetIndex);
    void setActiveSheet(std::size_t sheetIndex);
    [[nodiscard]] std::size_t activeSheetIndex() const noexcept;
    [[nodiscard]] QTableView* view(std::size_t sheetIndex) const { return views_.at(sheetIndex); }

    // Read a data file into the active sheet by its extension. Asks before
    // replacing data; false if refused or failed (already reported).
    bool importFile(const QString& path);
    bool importText(const QString& path, bool geoEas, st::io::ImportOptions options);
    bool loadSample(const QString& name);

public slots:
    void onLoadSample();
    void onImportCsv();
    void onExportCsv();
    void onImportGeoEas();
    void onExportGeoEas();
    void onImportGwcol();
    void onExportGwcol();

    void onAddColumn();
    void onRenameColumn();
    void onDeleteColumns();
    void onAddRows();
    void onDeleteRows();
    void onTransformColumn();
    void onSortColumn();
    void copySelection();
    void paste();
    void clearSelection();
    void onFind();
    void findNext();

signals:
    // Emitted after every change to sheet data.
    void sheetModified(std::size_t sheetIndex);
    void statusMessage(const QString& msg);

private:
    void setupToolbar(QWidget* toolbarHost);
    void showContextMenu(std::size_t sheetIndex, const QPoint& pos);
    void updateTabTitle(std::size_t sheetIndex);
    void sheetChanged(std::size_t sheetIndex, const QString& message = {});
    bool edit(const std::string& label, const std::function<void(st::model::Datasheet&)>& f,
              const QString& message = {});
    bool confirmReplace();
    void askAndImport(const QString& path, bool geoEas);
    bool afterImport(const st::core::Result<void>& res, const QString& message);
    void exportTo(const QString& title, const QString& filter, const QString& extension,
                  const std::function<st::core::Result<void>(const QString&, std::size_t)>& write);
    [[nodiscard]] const st::model::Datasheet& currentSheet() const;
    [[nodiscard]] std::vector<int> selectedColumns() const;
    [[nodiscard]] std::vector<int> selectedRows() const;
    [[nodiscard]] bool nameIsFree(const QString& name, int exceptColumn = -1);

    st::app::AppService& app_;
    QTabWidget* tabs_{nullptr};
    std::array<QTableView*, st::model::DataBook::kMaxSheets> views_{};
    std::array<SheetModel*, st::model::DataBook::kMaxSheets> models_{};
    QString findText_;
};

}  // namespace st::ui
