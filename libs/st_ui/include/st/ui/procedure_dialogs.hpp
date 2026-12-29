#pragma once
// =============================================================================
//  st/ui/procedure_dialogs.hpp — Schema-driven dialogs for IProcedure
// =============================================================================

#include "st/app/app_service.hpp"
#include "st/engine/procedure.hpp"
#include "st/model/datasheet.hpp"

#include <QCheckBox>
#include <QDialog>
#include <QLabel>
#include <QLineEdit>
#include <QListWidget>
#include <QPushButton>

#include <cstddef>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace st::ui {

class ProcedureInputDialog : public QDialog {
    Q_OBJECT
public:
    // `sheet` is the one unqualified column names refer to (default: the active sheet).
    // With `options` the dialog also has an Options... button.
    ProcedureInputDialog(const st::engine::ProcedureMetadata& meta,
                         const std::vector<st::engine::InputFieldSpec>& fields,
                         const st::model::DataBook& databook,
                         const st::engine::ProcedureRequest& initial,
                         QWidget* parent = nullptr,
                         std::vector<st::engine::OptionSpec> options = {},
                         std::optional<std::size_t> sheet = std::nullopt);

    [[nodiscard]] std::map<std::string, std::string> selectedInputs() const;
    [[nodiscard]] std::string selectExpression() const;
    [[nodiscard]] const nlohmann::json& options() const noexcept { return options_; }

    // Closes only when every required input and option is given.
    void accept() override;

protected:
    // Enter in the variable list
    bool eventFilter(QObject* watched, QEvent* event) override;

private slots:
    bool onOptions();
    void onTransform();

private:
    void insertCurrentVariable(const std::string& key);

    st::engine::ProcedureMetadata meta_;
    std::vector<st::engine::InputFieldSpec> fields_;
    std::vector<st::engine::OptionSpec> optionSpecs_;
    nlohmann::json options_;
    QListWidget* varList_{nullptr};
    std::map<std::string, QLineEdit*> fieldEdits_;
    std::string lastField_;
    QLineEdit* selectEdit_{nullptr};
    QLabel* error_{nullptr};
};

class ProcedureOptionsDialog : public QDialog {
    Q_OBJECT
public:
    ProcedureOptionsDialog(const st::engine::ProcedureMetadata& meta,
                           const std::vector<st::engine::OptionSpec>& specs,
                           const nlohmann::json& initial,
                           QWidget* parent = nullptr);

    // Only the options that differ from their default. Entries of `initial` that
    // are not in `specs` are kept.
    [[nodiscard]] nlohmann::json optionsJson() const;

    // Closes only when every value is valid.
    void accept() override;

    // Labels of required options without a value.
    [[nodiscard]] static QStringList missingRequired(const std::vector<st::engine::OptionSpec>& specs,
                                                     const nlohmann::json& options);

public slots:
    void resetToDefaults();

private:
    struct Value {
        nlohmann::json value;  // null = unset
        QString error;
    };
    [[nodiscard]] Value read(const st::engine::OptionSpec& spec) const;
    void write(const st::engine::OptionSpec& spec, const nlohmann::json& value);

    std::vector<st::engine::OptionSpec> specs_;
    nlohmann::json extra_;
    std::map<std::string, QWidget*> widgets_;
    QLabel* error_{nullptr};
};

// Shows the Python or R program text of a request and asks whether to run it.
class ScriptConsentDialog : public QDialog {
    Q_OBJECT
public:
    // `interpreter`: path from the preferences, or empty.
    ScriptConsentDialog(const QString& language, const QString& code, const QString& interpreter,
                        QWidget* parent = nullptr);
};

// True when the request contains no external code, or code that may run. Otherwise
// asks the user and remembers a yes for this exact text until the program ends.
[[nodiscard]] bool confirmExternalCode(QWidget* parent, st::app::AppService& app,
                                       const st::engine::IProcedure& proc,
                                       const st::engine::ProcedureRequest& request);
// One question for everything an XML script contains.
[[nodiscard]] bool confirmExternalCode(
    QWidget* parent, st::app::AppService& app,
    const std::vector<std::pair<std::shared_ptr<st::engine::IProcedure>, st::engine::ProcedureRequest>>& requests);

class TablesGraphsDialog : public QDialog {
    Q_OBJECT
public:
    // `explicitOutputs`: an empty `initialEnabled` means none instead of the defaults.
    TablesGraphsDialog(const st::engine::ProcedureMetadata& meta,
                       const std::vector<st::engine::OutputPaneSpec>& panes,
                       const std::vector<std::string>& initialEnabled,
                       QWidget* parent = nullptr,
                       bool explicitOutputs = false);

    [[nodiscard]] std::vector<std::string> enabledOutputs() const;

private:
    std::vector<std::pair<std::string, QCheckBox*>> checks_;
};

class SaveResultsDialog : public QDialog {
    Q_OBJECT
public:
    // `target`: sheet the columns go to, to warn before replacing one of its columns.
    SaveResultsDialog(const st::engine::ProcedureMetadata& meta,
                      const std::vector<st::engine::SaveItemSpec>& items,
                      QWidget* parent = nullptr,
                      const st::model::Datasheet* target = nullptr);

    [[nodiscard]] std::map<std::string, std::string> selectedMappings() const;

    // Closes only when the names are usable and any replacement is confirmed.
    void accept() override;

private:
    struct Row {
        std::string key;
        QCheckBox* check{nullptr};
        QLineEdit* nameEdit{nullptr};
    };
    std::vector<Row> rows_;
    std::vector<std::string> existing_;
    QLabel* error_{nullptr};
    QPushButton* okButton_{nullptr};
};

}  // namespace st::ui
