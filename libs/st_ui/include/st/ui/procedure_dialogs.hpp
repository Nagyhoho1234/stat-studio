#pragma once
// =============================================================================
//  st/ui/procedure_dialogs.hpp — Schema-driven dialogs for IProcedure
// =============================================================================

#include "st/engine/procedure.hpp"
#include "st/model/datasheet.hpp"

#include <QCheckBox>
#include <QDialog>
#include <QLineEdit>
#include <QListWidget>

#include <map>
#include <string>
#include <vector>

namespace st::ui {

class ProcedureInputDialog : public QDialog {
    Q_OBJECT
public:
    ProcedureInputDialog(const st::engine::ProcedureMetadata& meta,
                         const std::vector<st::engine::InputFieldSpec>& fields,
                         const st::model::DataBook& databook,
                         const st::engine::ProcedureRequest& initial,
                         QWidget* parent = nullptr);

    [[nodiscard]] std::map<std::string, std::string> selectedInputs() const;
    [[nodiscard]] std::string selectExpression() const;

private:
    std::vector<st::engine::InputFieldSpec> fields_;
    QListWidget* varList_{nullptr};
    std::map<std::string, QLineEdit*> fieldEdits_;
    QLineEdit* lastFocusedEdit_{nullptr};
    QLineEdit* selectEdit_{nullptr};
};

class ProcedureOptionsDialog : public QDialog {
    Q_OBJECT
public:
    ProcedureOptionsDialog(const st::engine::ProcedureMetadata& meta,
                           const std::vector<st::engine::OptionSpec>& specs,
                           const nlohmann::json& initial,
                           QWidget* parent = nullptr);

    [[nodiscard]] nlohmann::json optionsJson() const;

private:
    std::vector<st::engine::OptionSpec> specs_;
    std::map<std::string, QWidget*> widgets_;
};

class TablesGraphsDialog : public QDialog {
    Q_OBJECT
public:
    TablesGraphsDialog(const st::engine::ProcedureMetadata& meta,
                       const std::vector<st::engine::OutputPaneSpec>& panes,
                       const std::vector<std::string>& initialEnabled,
                       QWidget* parent = nullptr);

    [[nodiscard]] std::vector<std::string> enabledOutputs() const;

private:
    std::vector<std::pair<std::string, QCheckBox*>> checks_;
};

class SaveResultsDialog : public QDialog {
    Q_OBJECT
public:
    SaveResultsDialog(const st::engine::ProcedureMetadata& meta,
                      const std::vector<st::engine::SaveItemSpec>& items,
                      QWidget* parent = nullptr);

    [[nodiscard]] std::map<std::string, std::string> selectedMappings() const;

private:
    struct Row {
        std::string key;
        QCheckBox* check{nullptr};
        QLineEdit* nameEdit{nullptr};
    };
    std::vector<Row> rows_;
};

}  // namespace st::ui
