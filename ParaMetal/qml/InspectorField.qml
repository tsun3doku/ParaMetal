pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls
import QtQuick.Layouts

Item {
    id: root
    required property QtObject theme
    property var parameter: null
    property string label: parameter ? parameter.name : ""
    property string editor: "number"
    property var minimum: null
    property var maximum: null
    property real step: 0
    property int decimals: 3
    property var choices: []
    property bool compact: false
    property bool editable: false
    signal valueEdited(var value)

    readonly property bool hasRange: (root.editor === "slider") || (minimum !== null && maximum !== null)

    function selectedChoiceText() {
        if (!root.parameter) return ""
        const value = String(root.parameter.value)
        const items = root.choices.length > 0 ? root.choices : root.parameter.options
        for (let index = 0; index < items.length; ++index) {
            const item = items[index]
            const itemValue = item.value === undefined ? item : item.value
            if (String(itemValue) === value)
                return String(item.text === undefined ? item : item.text)
        }
        return ""
    }

    function resolveChoiceValue(text) {
        const needle = String(text).toLocaleLowerCase()
        const items = root.choices.length > 0 ? root.choices : (root.parameter ? root.parameter.options : [])
        for (let index = 0; index < items.length; ++index) {
            const item = items[index]
            const itemText = String(item.text === undefined ? item : item.text)
            if (itemText.toLocaleLowerCase() === needle)
                return item.value === undefined ? item : item.value
        }
        return text
    }

    implicitHeight: 22
    visible: parameter !== null && parameter !== undefined

    RowLayout {
        anchors.fill: parent
        spacing: root.theme.inspectorLabelSpacing

        Text {
            visible: root.label.length > 0
            Layout.preferredWidth: root.label.length === 0 ? 0 : (root.compact ? root.theme.inspectorCompactLabelWidth : root.theme.inspectorLabelWidth)
            text: root.label
            color: root.theme.text
            font: root.theme.regularFont
            elide: Text.ElideRight
        }

        UiNumberBox {
            id: numberBox
            theme: root.theme
            visible: root.editor === "number" || root.editor === "slider"
            Layout.fillWidth: true
            value: root.parameter ? Number(root.parameter.value) : 0
            minimum: root.minimum
            maximum: root.maximum
            hasRange: root.hasRange
            stepDecimals: root.decimals
            integerValue: root.decimals === 0
            step: root.step
            onValueEdited: val => root.valueEdited(val)
        }

        TextField {
            id: textField
            visible: root.editor === "text"
            Layout.fillWidth: true
            Layout.preferredHeight: 22
            text: root.parameter ? String(root.parameter.value) : ""
            color: root.theme.text
            selectionColor: root.theme.accent
            selectedTextColor: root.theme.onAccentText
            font: root.theme.regularFont
            padding: 4
            leftPadding: 7
            verticalAlignment: TextInput.AlignVCenter
            background: Rectangle {
                radius: 3
                color: root.theme.inputBackground
                border.width: 1
                border.color: textField.activeFocus ? root.theme.accent : root.theme.border
            }
            onEditingFinished: {
                if (root.parameter) root.valueEdited(text)
            }
        }

        UiCheckBox {
            theme: root.theme
            visible: root.editor === "bool"
            Layout.fillWidth: visible
            checked: root.parameter ? Boolean(root.parameter.value) : false
            text: ""
            onToggled: root.valueEdited(checked)
        }

        UiComboBox {
            id: combo
            theme: root.theme
            visible: root.editor === "combo"
            Layout.fillWidth: visible
            Layout.preferredHeight: 22
            searchable: root.editable
            fallbackText: root.editable && root.parameter ? String(root.parameter.value) : ""
            model: root.choices.length > 0 ? root.choices : (root.parameter ? root.parameter.options : [])
            textRole: model && model.length > 0 && model[0].text !== undefined ? "text" : ""
            valueRole: model && model.length > 0 && model[0].value !== undefined ? "value" : ""
            currentIndex: {
                if (!root.parameter) return -1
                const value = String(root.parameter.value)
                for (let index = 0; index < model.length; ++index) {
                    const item = model[index]
                    if (String(item.value === undefined ? item : item.value) === value) return index
                }
                return -1
            }
            onActivated: {
                const item = model[currentIndex]
                if (item !== undefined)
                    root.valueEdited(item.value === undefined ? item : item.value)
            }
            onTextCommitted: text => root.valueEdited(root.resolveChoiceValue(text))
        }
    }
}
