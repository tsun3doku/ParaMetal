pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import QtQuick.Dialogs

Column {
    id: root
    required property QtObject theme
    required property QtObject graphModel
    required property QtObject inspectorModel
    required property QtObject runtimeNotifier
    property int nodeId: 0
    property int dataRevision: 0
    readonly property bool panelActive: root.nodeId > 0 &&
        root.inspectorModel.activeNodeId === root.nodeId
    readonly property var nodeParameters: {
        root.dataRevision
        if (root.nodeId <= 0) return []
        return root.graphModel.nodeParameters(root.nodeId)
    }
    readonly property var nodeActions: {
        root.dataRevision
        if (root.nodeId <= 0) return []
        return root.graphModel.nodeActions(root.nodeId)
    }
    readonly property string nodeTypeId: {
        root.dataRevision
        return root.nodeId > 0 ? root.graphModel.nodeType(root.nodeId) : ""
    }
    readonly property string nodeDescriptionText: {
        root.dataRevision
        return root.nodeId > 0 ? root.graphModel.nodeDescription(root.nodeId) : ""
    }
    readonly property var nodeInspection: root.panelActive
        ? root.inspectorModel.activeInspection : []
    readonly property var nodeParameterChoices: root.panelActive
        ? root.inspectorModel.activeParameterChoices : ({})
    readonly property var exportLabels: root.panelActive
        ? root.inspectorModel.activeExportProductLabels : []
    readonly property int exportIndex: root.panelActive
        ? root.inspectorModel.activeExportProductIndex : -1
    readonly property var exportFormats: root.panelActive
        ? root.inspectorModel.activeExportProductFormats : []
    readonly property string exportFormat: root.panelActive
        ? root.inspectorModel.activeExportProductFormat : ""
    readonly property bool exportAvailable: root.panelActive &&
        root.inspectorModel.activeExportProductAvailable
    readonly property string exportStatus: root.panelActive
        ? root.inspectorModel.activeExportProductStatus : ""
    readonly property string exportError: root.panelActive
        ? root.inspectorModel.activeExportProductsError : ""

    property bool heatSolveActive: false
    property bool heatSolvePaused: false
    property string heatSolveErrorText: ""
    property string serialConnectionText: "Not used by an active Heat Solve"
    property string serialTemperatureText: "--"
    property string serialPollingRateText: "--"
    property var probeTemperatures: []
    property string exportStatusText: ""
    property bool exportStatusSuccess: true
    property int probePickingOwnerNodeId: 0

    width: parent ? parent.width : implicitWidth
    height: implicitHeight

    function refreshNodeStatus() {
        const nodeId = root.nodeId
        if (nodeId > 0) {
            root.probeTemperatures = root.runtimeNotifier.heatProbeTemperatures(nodeId)
            root.serialConnectionText = root.runtimeNotifier.serialConnectionText(nodeId)
            root.serialTemperatureText = root.runtimeNotifier.serialTemperatureText(nodeId)
            root.serialPollingRateText = root.runtimeNotifier.serialPollingRateText(nodeId)
            root.exportStatusText = root.runtimeNotifier.exportStatusMessage(nodeId)
            root.exportStatusSuccess = root.runtimeNotifier.exportStatusSuccess(nodeId)
        } else {
            root.probeTemperatures = []
            root.serialConnectionText = "Not used by an active Heat Solve"
            root.serialTemperatureText = "--"
            root.serialPollingRateText = "--"
            root.exportStatusText = ""
            root.exportStatusSuccess = true
        }
    }

    Connections {
        target: root.runtimeNotifier
        function onHeatSolveStatusChanged(active, paused) {
            root.heatSolveActive = active
            root.heatSolvePaused = paused
        }
        function onHeatSolveErrorChanged(error) {
            root.heatSolveErrorText = error
        }
        function onSerialStatusChanged(nodeId, connection, temperature, pollingRate) {
            if (root.nodeId === nodeId) {
                root.serialConnectionText = connection
                root.serialTemperatureText = temperature
                root.serialPollingRateText = pollingRate
            }
        }
        function onHeatProbeTemperaturesChanged(nodeId, temperatures) {
            if (root.nodeId === nodeId) {
                root.probeTemperatures = temperatures
            }
        }
        function onExportStatusChanged(nodeId, success, message) {
            if (root.nodeId === nodeId) {
                root.exportStatusText = message
                root.exportStatusSuccess = success
            }
        }
    }

    Connections {
        target: root.inspectorModel
        function onActiveNodeChanged() {
            if (root.panelActive) root.refreshNodeStatus()
        }
    }

    Connections {
        target: root.graphModel
        function onNodeDataChanged(nodeId) {
            if (root.nodeId > 0 && (nodeId === root.nodeId || nodeId <= 0)) {
                root.dataRevision++
            }
        }
        function onProbePickingActiveChanged() {
            if (!root.graphModel.probePickingActive) {
                root.probePickingOwnerNodeId = 0
            }
        }
    }

    Component.onCompleted: {
        root.heatSolveActive = root.runtimeNotifier.heatSolveActive()
        root.heatSolvePaused = root.runtimeNotifier.heatSolvePaused()
        root.heatSolveErrorText = root.runtimeNotifier.heatSolveError()
        root.refreshNodeStatus()
    }

    function parameter(parameterId) {
        const parameters = root.nodeParameters
        for (let index = 0; index < parameters.length; ++index) {
            if (parameters[index].id === parameterId) return parameters[index]
        }
        return null
    }

    function groupSelectionActionId() {
        const actions = root.nodeActions
        for (let index = 0; index < actions.length; ++index) {
            if (actions[index].type === 0)
                return actions[index].id
        }
        return -1
    }

    function setValue(parameterId, value) {
        if (root.nodeId <= 0) return
        if (!root.panelActive) root.inspectorModel.activateNode(root.nodeId)
        root.exportStatusText = ""
        root.graphModel.setNodeParameterValue(root.nodeId, parameterId, value)
    }
    function panelForType(typeId) {
        switch (String(typeId)) {
        case "model": return modelPanel
        case "transform": return transformPanel
        case "remesh": return remeshPanel
        case "voronoi": return voronoiPanel
        case "heat_model": return heatModelPanel
        case "fluid":
        case "heat_fluid": return heatFluidPanel
        case "heat_solve": return heatSolvePanel
        case "boundary_conditions": return boundaryConditionsPanel
        case "serial_temperature": return serialTemperaturePanel
        case "heat_probe": return heatProbePanel
        case "points": return pointsPanel
        case "merge": return mergePanel
        case "write": return writePanel
        default: return genericPanel
        }
    }

    Text {
        visible: root.nodeId > 0 && root.nodeDescriptionText.length > 0
        width: root.width
        leftPadding: 12
        rightPadding: 12
        topPadding: 8
        bottomPadding: 4
        text: root.nodeDescriptionText
        color: root.theme.secondaryText
        font.family: root.theme.fontFamily
        font.pixelSize: root.theme.descriptionFontSize
        font.weight: Font.Light
        wrapMode: Text.Wrap
    }

    Item {
        width: root.width
        height: panelLoader.item ? panelLoader.item.implicitHeight + 16 : 0

        Loader {
            id: panelLoader
            x: 12
            y: 8
            width: Math.max(1, root.width - 24)
            visible: root.nodeId > 0
            sourceComponent: root.panelForType(root.nodeTypeId)
        }
    }

    Component {
        id: modelPanel
        Column {
            width: panelLoader.width
            spacing: root.theme.inspectorRowSpacing
            Text { text: qsTr("Model File:"); color: root.theme.text; font: root.theme.regularFont }
            RowLayout {
                width: parent.width
                TextField {
                    Layout.fillWidth: true
                    Layout.preferredHeight: 22
                    readOnly: true
                    text: root.parameter(1) ? root.parameter(1).value : ""
                    color: root.theme.text
                    font: root.theme.regularFont
                    background: Rectangle { radius: 3; color: root.theme.inputBackground; border.width: 1; border.color: root.theme.border }
                }
                Button {
                    Layout.preferredWidth: 22
                    Layout.preferredHeight: 22
                    padding: 0
                    contentItem: Item {
                        Image {
                            anchors.centerIn: parent
                            width: 16
                            height: 16
                            source: "../textures/icons/File/open/32w/Artboard 1.png"
                            fillMode: Image.PreserveAspectFit
                        }
                    }
                    background: Rectangle {
                        radius: 4
                        color: parent.hovered ? root.theme.sourceButtonHover : root.theme.sourceButton
                        border.width: 1
                        border.color: root.theme.sourceButtonBorder
                    }
                    onClicked: {
                        modelDialog.targetNodeId = root.nodeId
                        modelDialog.open()
                    }
                }
            }
            FileDialog {
                id: modelDialog
                property int targetNodeId: 0
                title: qsTr("Select Model File")
                nameFilters: [qsTr("3D Models (*.obj *.stl)"), qsTr("OBJ files (*.obj)"), qsTr("STL files (*.stl)"), qsTr("All files (*)")]
                onAccepted: {
                    let path = selectedFile.toString()
                    if (path.indexOf("file:///") === 0) path = path.substring(8)
                    const decoded = decodeURIComponent(path)
                    if (modelDialog.targetNodeId > 0 &&
                        root.graphModel.containsNode(modelDialog.targetNodeId)) {
                        root.graphModel.setNodeParameterValue(modelDialog.targetNodeId, 1, decoded)
                    }
                }
            }
            InspectorField { width: parent.width; theme: root.theme; editor: "combo"; label: qsTr("Import Units"); parameter: root.parameter(2); onValueEdited: value => root.setValue(2, value) }
        }
    }

    Component {
        id: transformPanel
        Column {
            width: panelLoader.width
            spacing: root.theme.inspectorGroupSpacing

            Column {
                width: parent.width
                spacing: root.theme.inspectorRowSpacing
                Text { text: qsTr("Translate"); color: root.theme.headingText; font: root.theme.regularFont }
                Column {
                    width: parent.width
                    spacing: root.theme.inspectorBoxSpacing
                    InspectorField { width: parent.width; theme: root.theme; compact: true; label: "X"; parameter: root.parameter(1); decimals: 4; onValueEdited: value => root.setValue(1, value) }
                    InspectorField { width: parent.width; theme: root.theme; compact: true; label: "Y"; parameter: root.parameter(2); decimals: 4; onValueEdited: value => root.setValue(2, value) }
                    InspectorField { width: parent.width; theme: root.theme; compact: true; label: "Z"; parameter: root.parameter(3); decimals: 4; onValueEdited: value => root.setValue(3, value) }
                }
            }

            Column {
                width: parent.width
                spacing: root.theme.inspectorRowSpacing
                Text { text: qsTr("Rotate"); color: root.theme.headingText; font: root.theme.regularFont }
                Column {
                    width: parent.width
                    spacing: root.theme.inspectorBoxSpacing
                    InspectorField { width: parent.width; theme: root.theme; compact: true; label: "X"; parameter: root.parameter(4); decimals: 3; onValueEdited: value => root.setValue(4, value) }
                    InspectorField { width: parent.width; theme: root.theme; compact: true; label: "Y"; parameter: root.parameter(5); decimals: 3; onValueEdited: value => root.setValue(5, value) }
                    InspectorField { width: parent.width; theme: root.theme; compact: true; label: "Z"; parameter: root.parameter(6); decimals: 3; onValueEdited: value => root.setValue(6, value) }
                }
            }

            Column {
                width: parent.width
                spacing: root.theme.inspectorRowSpacing
                Text { text: qsTr("Scale"); color: root.theme.headingText; font: root.theme.regularFont }
                Column {
                    width: parent.width
                    spacing: root.theme.inspectorBoxSpacing
                    InspectorField { width: parent.width; theme: root.theme; compact: true; label: "X"; parameter: root.parameter(7); decimals: 4; onValueEdited: value => root.setValue(7, value) }
                    InspectorField { width: parent.width; theme: root.theme; compact: true; label: "Y"; parameter: root.parameter(8); decimals: 4; onValueEdited: value => root.setValue(8, value) }
                    InspectorField { width: parent.width; theme: root.theme; compact: true; label: "Z"; parameter: root.parameter(9); decimals: 4; onValueEdited: value => root.setValue(9, value) }
                }
            }
        }
    }


    Component {
        id: remeshPanel
        Column {
            width: panelLoader.width; spacing: root.theme.inspectorRowSpacing
            Column {
                width: parent.width; spacing: root.theme.inspectorBoxSpacing
                InspectorField { width: parent.width; theme: root.theme; editor: "slider"; label: qsTr("Iterations"); parameter: root.parameter(1); minimum: 1; maximum: 1000; decimals: 0; onValueEdited: value => root.setValue(1, value) }
            InspectorField { width: parent.width; theme: root.theme; editor: "slider"; label: qsTr("Min Angle"); parameter: root.parameter(2); minimum: 0; maximum: 60; decimals: 1; onValueEdited: value => root.setValue(2, value) }
            InspectorField { width: parent.width; theme: root.theme; editor: "slider"; label: qsTr("Max Edge Length"); parameter: root.parameter(3); minimum: .001; maximum: 1; decimals: 4; onValueEdited: value => root.setValue(3, value) }
                InspectorField { width: parent.width; theme: root.theme; editor: "slider"; label: qsTr("Step Size"); parameter: root.parameter(4); minimum: .01; maximum: 1; decimals: 2; onValueEdited: value => root.setValue(4, value) }
            }
            InspectorField { width: parent.width; theme: root.theme; editor: "bool"; label: qsTr("Remesh Overlay"); parameter: root.parameter(6); onValueEdited: value => root.setValue(6, value) }
            InspectorField { width: parent.width; theme: root.theme; editor: "bool"; label: qsTr("Face Normals"); parameter: root.parameter(7); onValueEdited: value => root.setValue(7, value) }
            InspectorField { width: parent.width; theme: root.theme; editor: "bool"; label: qsTr("Vertex Normals"); parameter: root.parameter(8); onValueEdited: value => root.setValue(8, value) }
            InspectorField { width: parent.width; theme: root.theme; editor: "slider"; label: qsTr("Normal Length"); parameter: root.parameter(9); minimum: .001; maximum: 1; decimals: 3; onValueEdited: value => root.setValue(9, value) }
        }
    }

    Component {
        id: voronoiPanel
        Column {
            width: panelLoader.width; spacing: root.theme.inspectorRowSpacing
            Column {
                width: parent.width; spacing: root.theme.inspectorBoxSpacing
            InspectorField { width: parent.width; theme: root.theme; editor: "slider"; label: qsTr("Voxel Resolution"); parameter: root.parameter(2); minimum: 1; maximum: 1024; decimals: 0; onValueEdited: value => root.setValue(2, value) }
            InspectorField { width: parent.width; theme: root.theme; editor: "slider"; label: qsTr("Volume Grid Padding"); parameter: root.parameter(5); minimum: 0.0; maximum: .1; decimals: 4; onValueEdited: value => root.setValue(5, value) }
            InspectorField { width: parent.width; theme: root.theme; editor: "slider"; label: qsTr("Maximum Contact Gap"); parameter: root.parameter(6); minimum: .000001; maximum: .01; decimals: 6; onValueEdited: value => root.setValue(6, value) }
            InspectorField { width: parent.width; theme: root.theme; editor: "slider"; label: qsTr("Lloyd Iterations"); parameter: root.parameter(7); minimum: 0; maximum: 4; decimals: 0; onValueEdited: value => root.setValue(7, value) }
            InspectorField { width: parent.width; theme: root.theme; editor: "number"; label: qsTr("Lloyd Volume Threshold"); parameter: root.parameter(9); decimals: 8; onValueEdited: value => root.setValue(9, value) }
                InspectorField { width: parent.width; theme: root.theme; editor: "slider"; label: qsTr("Lloyd Damping"); parameter: root.parameter(10); minimum: .05; maximum: 1; decimals: 2; onValueEdited: value => root.setValue(10, value) }
            }
            InspectorField { width: parent.width; theme: root.theme; editor: "bool"; label: qsTr("Show Voronoi"); parameter: root.parameter(3); onValueEdited: value => root.setValue(3, value) }
            InspectorField { width: parent.width; theme: root.theme; editor: "bool"; label: qsTr("Show Points"); parameter: root.parameter(4); onValueEdited: value => root.setValue(4, value) }
            InspectorField { width: parent.width; theme: root.theme; editor: "bool"; label: qsTr("Show Contact Manifold"); parameter: root.parameter(8); onValueEdited: value => root.setValue(8, value) }
        }
    }

    Component {
        id: heatModelPanel
        Column {
            width: panelLoader.width; spacing: root.theme.inspectorRowSpacing
            InspectorField { width: parent.width; theme: root.theme; editor: "combo"; label: qsTr("Material Preset"); parameter: root.parameter(7); onValueEdited: value => { if (!root.panelActive) root.inspectorModel.activateNode(root.nodeId); graphModel.setHeatMaterialPreset(root.nodeId, value) } }
            Column {
                width: parent.width; spacing: root.theme.inspectorBoxSpacing
                InspectorField { width: parent.width; theme: root.theme; label: qsTr("Initial Temperature (C)"); parameter: root.parameter(4); decimals: 2; onValueEdited: value => root.setValue(4, value) }
            InspectorField { width: parent.width; theme: root.theme; label: qsTr("Power Density (W/m³)"); parameter: root.parameter(10); onValueEdited: value => root.setValue(10, value) }
            InspectorField { width: parent.width; theme: root.theme; label: qsTr("Density (kg/m³)"); parameter: root.parameter(1); decimals: 1; onValueEdited: value => root.setValue(1, value) }
            InspectorField { width: parent.width; theme: root.theme; label: qsTr("Specific Heat (J/(kg·K))"); parameter: root.parameter(2); decimals: 1; onValueEdited: value => root.setValue(2, value) }
                InspectorField { width: parent.width; theme: root.theme; label: qsTr("Conductivity (W/(m·K))"); parameter: root.parameter(3); decimals: 2; onValueEdited: value => root.setValue(3, value) }
            }
            InspectorField { width: parent.width; theme: root.theme; editor: "bool"; label: qsTr("Fixed Temperature"); parameter: root.parameter(11); onValueEdited: value => root.setValue(11, value) }
            InspectorField { visible: root.parameter(11) && root.parameter(11).value; width: parent.width; theme: root.theme; label: qsTr("Temperature (C)"); parameter: root.parameter(12); decimals: 2; onValueEdited: value => root.setValue(12, value) }
        }
    }

    Component {
        id: heatFluidPanel
        Column {
            width: panelLoader.width; spacing: root.theme.inspectorRowSpacing
            Column {
                width: parent.width; spacing: root.theme.inspectorBoxSpacing
                InspectorField { width: parent.width; theme: root.theme; label: qsTr("Initial Temperature (C)"); parameter: root.parameter(4); decimals: 2; onValueEdited: value => root.setValue(4, value) }
                InspectorField { width: parent.width; theme: root.theme; label: qsTr("Density (kg/m³)"); parameter: root.parameter(1); decimals: 3; onValueEdited: value => root.setValue(1, value) }
                InspectorField { width: parent.width; theme: root.theme; label: qsTr("Specific Heat (J/(kg·K))"); parameter: root.parameter(2); decimals: 1; onValueEdited: value => root.setValue(2, value) }
                InspectorField { width: parent.width; theme: root.theme; label: qsTr("Conductivity (W/(m·K))"); parameter: root.parameter(3); decimals: 3; onValueEdited: value => root.setValue(3, value) }
                InspectorField { width: parent.width; theme: root.theme; label: qsTr("Kinematic Viscosity (m²/s)"); parameter: root.parameter(9); decimals: 8; onValueEdited: value => root.setValue(9, value) }
            }
        }
    }

    Component {
        id: heatSolvePanel
        Column {
            width: panelLoader.width; spacing: root.theme.inspectorRowSpacing
            RowLayout {
                width: parent.width
                Text { text: qsTr("Status:"); color: root.theme.text; font: root.theme.regularFont }
                Text {
                    Layout.fillWidth: true
                    text: root.heatSolveActive
                        ? (root.heatSolvePaused ? qsTr("Paused") : qsTr("Running"))
                        : (root.parameter(1) && root.parameter(1).value
                            ? (root.parameter(2) && root.parameter(2).value ? qsTr("Pending Pause") : qsTr("Pending Start"))
                            : qsTr("Stopped"))
                    color: root.theme.text
                    font: root.theme.regularFont
                }
            }
            Column {
                width: parent.width; spacing: root.theme.inspectorBoxSpacing
                InspectorField { width: parent.width; theme: root.theme; editor: "slider"; label: qsTr("Simulation Duration (s)"); parameter: root.parameter(11); minimum: .1; maximum: 60; decimals: 1; onValueEdited: value => root.setValue(11, value) }
            InspectorField { width: parent.width; theme: root.theme; label: qsTr("Max PCG Iterations"); parameter: root.parameter(30); decimals: 0; onValueEdited: value => root.setValue(30, value) }
            InspectorField { width: parent.width; theme: root.theme; label: qsTr("PCG Tolerance"); parameter: root.parameter(31); decimals: 6; onValueEdited: value => root.setValue(31, value) }
            }
            InspectorField { width: parent.width; theme: root.theme; editor: "bool"; label: qsTr("Show Heat Overlay"); parameter: root.parameter(5); onValueEdited: value => root.setValue(5, value) }
            InspectorField { width: parent.width; theme: root.theme; editor: "bool"; label: qsTr("Show Isocontours"); parameter: root.parameter(32); onValueEdited: value => root.setValue(32, value) }
            InspectorField { width: parent.width; theme: root.theme; editor: "slider"; label: qsTr("Isocontour Spacing (C)"); parameter: root.parameter(34); minimum: 0.1; maximum: 1000; decimals: 1; onValueEdited: value => root.setValue(34, value) }
            InspectorField { width: parent.width; theme: root.theme; editor: "bool"; label: qsTr("Show Flux Vectors"); parameter: root.parameter(7); onValueEdited: value => root.setValue(7, value) }
            InspectorField { width: parent.width; theme: root.theme; editor: "bool"; label: qsTr("Show Heat Palette"); parameter: root.parameter(9); onValueEdited: value => root.setValue(9, value) }
            InspectorField { width: parent.width; theme: root.theme; editor: "slider"; label: qsTr("Flux Vector Scale"); parameter: root.parameter(8); minimum: 0; maximum: 10; decimals: 2; onValueEdited: value => root.setValue(8, value) }
            InspectorField { width: parent.width; theme: root.theme; editor: "bool"; label: qsTr("Show Domain Box"); parameter: root.parameter(14); onValueEdited: value => root.setValue(14, value) }
            InspectorField { width: parent.width; theme: root.theme; editor: "bool"; label: qsTr("Show Fluid Volume"); parameter: root.parameter(15); onValueEdited: value => root.setValue(15, value) }
            InspectorField { visible: root.parameter(15) && root.parameter(15).value; width: parent.width; theme: root.theme; editor: "slider"; label: qsTr("Fluid Volume Opacity"); parameter: root.parameter(16); minimum: 0.01; maximum: 1.0; decimals: 2; onValueEdited: value => root.setValue(16, value) }

            Text {
                width: parent.width
                visible: root.heatSolveErrorText !== ""
                text: qsTr("Error: %1").arg(root.heatSolveErrorText)
                color: "#ff7a7a"
                font: root.theme.descriptionFont
                wrapMode: Text.Wrap
            }
        }
    }

    Component {
        id: boundaryConditionsPanel
        Column {
            width: panelLoader.width; spacing: root.theme.inspectorRowSpacing

            Item {
                width: 22
                height: 22

                Rectangle {
                    anchors.fill: parent
                    radius: 4
                    color: graphModel.boundaryFaceSelectionActive
                        ? Qt.rgba(root.theme.accent.r, root.theme.accent.g, root.theme.accent.b, 0.2)
                        : (selectMouse.containsMouse ? root.theme.sourceButtonHover : "transparent")
                    border.width: 1
                    border.color: graphModel.boundaryFaceSelectionActive ? root.theme.accent : "transparent"
                }

                Image {
                    anchors.centerIn: parent
                    width: 18
                    height: 18
                    source: "../textures/icons/Select/128w/Artboard 1.png"
                    fillMode: Image.PreserveAspectFit
                    smooth: true
                    mipmap: true
                }

                MouseArea {
                    id: selectMouse
                    anchors.fill: parent
                    enabled: root.nodeId > 0 &&
                        root.graphModel.selectedNodeId === root.nodeId
                    hoverEnabled: true
                    cursorShape: enabled ? Qt.PointingHandCursor : Qt.ArrowCursor
                    ToolTip.visible: containsMouse
                    ToolTip.text: enabled
                        ? (graphModel.boundaryFaceSelectionActive
                            ? qsTr("Disable boundary face selection")
                            : qsTr("Enable boundary face selection"))
                        : qsTr("Select this node in the graph to edit boundary faces")
                    onClicked: graphModel.setBoundaryFaceSelectionActive(!graphModel.boundaryFaceSelectionActive)
                }
            }
        }
    }

    Component {
        id: serialTemperaturePanel
        Column {
            width: panelLoader.width; spacing: root.theme.inspectorRowSpacing
            InspectorField { width: parent.width; theme: root.theme; editor: "bool"; label: qsTr("Enabled"); parameter: root.parameter(1); onValueEdited: value => root.setValue(1, value) }
            RowLayout {
                width: parent.width
                InspectorField { Layout.fillWidth: true; theme: root.theme; editor: "combo"; label: qsTr("Port"); parameter: root.parameter(2); choices: graphModel.serialPorts; onValueEdited: value => root.setValue(2, value) }
                Button { text: qsTr("Refresh"); onClicked: graphModel.refreshSerialPorts() }
            }
            InspectorField { width: parent.width; theme: root.theme; editor: "combo"; label: qsTr("Baud Rate"); parameter: root.parameter(3); choices: [9600,19200,38400,57600,115200,230400]; onValueEdited: value => root.setValue(3, value) }
            RowLayout {
                width: parent.width
                Text { text: qsTr("Status:"); color: root.theme.text; font: root.theme.regularFont }
                Text { Layout.fillWidth: true; text: root.serialConnectionText; color: root.theme.text; font: root.theme.regularFont; wrapMode: Text.Wrap }
            }
            RowLayout {
                width: parent.width
                Text { text: qsTr("Latest Temperature:"); color: root.theme.text; font: root.theme.regularFont }
                Text { Layout.fillWidth: true; text: root.serialTemperatureText; color: root.theme.text; font: root.theme.regularFont }
            }
            RowLayout {
                width: parent.width
                Text { text: qsTr("Polling Rate:"); color: root.theme.text; font: root.theme.regularFont }
                Text { Layout.fillWidth: true; text: root.serialPollingRateText; color: root.theme.text; font: root.theme.regularFont }
            }
        }
    }

    Component {
        id: pointsPanel
        Column {
            width: panelLoader.width; spacing: root.theme.inspectorRowSpacing
            InspectorField { width: parent.width; theme: root.theme; label: qsTr("Point Count"); parameter: root.parameter(1); decimals: 0; onValueEdited: value => root.setValue(1, value) }
            Column {
                width: parent.width
                spacing: root.theme.inspectorRowSpacing
                Text { text: qsTr("Dimensions"); color: root.theme.headingText; font: root.theme.regularFont }
                Column {
                    width: parent.width
                    spacing: root.theme.inspectorBoxSpacing
                    InspectorField { width: parent.width; theme: root.theme; compact: true; label: "X"; parameter: root.parameter(2); decimals: 6; onValueEdited: value => root.setValue(2, value) }
                    InspectorField { width: parent.width; theme: root.theme; compact: true; label: "Y"; parameter: root.parameter(3); decimals: 6; onValueEdited: value => root.setValue(3, value) }
                    InspectorField { width: parent.width; theme: root.theme; compact: true; label: "Z"; parameter: root.parameter(4); decimals: 6; onValueEdited: value => root.setValue(4, value) }
                }
            }
        }
    }

    Component {
        id: mergePanel
        Column {
            width: panelLoader.width; spacing: root.theme.inspectorRowSpacing
            InspectorField {
                width: parent.width
                theme: root.theme
                label: qsTr("Merge Distance")
                parameter: root.parameter(1)
                decimals: 6
                minimum: 0.0
                maximum: 10.0
                onValueEdited: value => root.setValue(1, value)
            }
        }
    }

    Component {
        id: writePanel
        Column {
            id: writeCol
            width: panelLoader.width
            spacing: root.theme.inspectorRowSpacing
            property string lastCommittedPath: ""

            function fileDialogUrl(path) {
                const normalized = String(path).replace(/\\/g, "/")
                if (/^[A-Za-z]:\//.test(normalized)) return "file:///" + normalized
                if (normalized.startsWith("/")) return "file://" + normalized
                return "file:///"
            }

            function activePath() {
                return root.nodeId > 0 ? root.graphModel.nodeWriteFile(root.nodeId) : ""
            }

            function refreshFromActive(forceField) {
                const currentVal = activePath()
                writeCol.lastCommittedPath = currentVal
                if (forceField || !writePathField.activeFocus) {
                    writePathField.text = currentVal
                }
            }

            function commitPath(nodeId, path) {
                if (nodeId <= 0 || root.graphModel.nodeType(nodeId) !== "write") return
                const previousPath = nodeId === root.nodeId
                    ? writeCol.lastCommittedPath
                    : root.graphModel.nodeWriteFile(nodeId)
                if (path !== previousPath) {
                    if (nodeId === root.nodeId) {
                        writeCol.lastCommittedPath = path
                        root.exportStatusText = ""
                    }
                    root.graphModel.setNodeParameterValue(nodeId, 1, path)
                    root.runtimeNotifier.clearExportStatus(nodeId)
                }
            }

            Component.onCompleted: refreshFromActive(true)

            Connections {
                target: root
                function onDataRevisionChanged() {
                    writeCol.refreshFromActive(false)
                }
            }
            Connections {
                target: root.inspectorModel
                function onActiveNodeChanged() {
                    writeCol.refreshFromActive(false)
                }
            }

            Text {
                text: qsTr("File:")
                color: root.theme.text
                font: root.theme.regularFont
            }
            RowLayout {
                width: parent.width
                spacing: 7
                TextField {
                    id: writePathField
                    Layout.fillWidth: true
                    Layout.preferredHeight: 22
                    text: root.nodeId > 0
                        ? root.graphModel.nodeWriteFile(root.nodeId)
                        : ""
                    color: root.theme.text
                    font: root.theme.regularFont
                    background: Rectangle {
                        radius: 3
                        color: root.theme.inputBackground
                        border.width: 1
                        border.color: root.theme.border
                    }
                    onEditingFinished: {
                        if (!root.panelActive) root.inspectorModel.activateNode(root.nodeId)
                        writeCol.commitPath(root.nodeId, text)
                    }
                }
                Button {
                    Layout.preferredWidth: 22
                    Layout.preferredHeight: 22
                    padding: 0
                    contentItem: Item {
                        Image {
                            anchors.centerIn: parent
                            width: 16
                            height: 16
                            source: "../textures/icons/File/open/32w/Artboard 1.png"
                            fillMode: Image.PreserveAspectFit
                        }
                    }
                    background: Rectangle {
                        radius: 4
                        color: parent.hovered ? root.theme.sourceButtonHover : root.theme.sourceButton
                        border.width: 1
                        border.color: root.theme.sourceButtonBorder
                    }
                    onClicked: {
                        exportFileDialog.targetNodeId = root.nodeId
                        exportFileDialog.open()
                    }
                }
            }
            FileDialog {
                id: exportFileDialog
                property int targetNodeId: 0
                title: qsTr("Select Export File")
                fileMode: FileDialog.SaveFile
                defaultSuffix: root.exportFormat.toLowerCase()
                currentFile: writeCol.fileDialogUrl(writePathField.text)
                onAccepted: {
                    let path = selectedFile.toString()
                    if (path.indexOf("file:///") === 0) {
                        const drivePath = /^[A-Za-z]:/.test(path.substring(8))
                        path = path.substring(drivePath ? 8 : 7)
                    }
                    const decoded = decodeURIComponent(path)
                    if (exportFileDialog.targetNodeId === root.nodeId) {
                        writePathField.text = decoded
                    }
                    writeCol.commitPath(exportFileDialog.targetNodeId, decoded)
                }
            }

            RowLayout {
                width: parent.width
                spacing: root.theme.inspectorLabelSpacing
                Text {
                    text: qsTr("Product")
                    color: root.theme.text
                    font: root.theme.regularFont
                }
                UiComboBox {
                    id: exportProductCombo
                    theme: root.theme
                    Layout.fillWidth: true
                    model: root.exportLabels
                    currentIndex: root.exportIndex
                    placeholderText: qsTr("None")
                    onActivated: {
                        if (!root.panelActive) root.inspectorModel.activateNode(root.nodeId)
                        root.graphModel.selectExportProduct(
                            root.nodeId,
                            root.inspectorModel.activeExportProductRow(currentIndex))
                    }
                }
            }

            Text {
                width: parent.width
                visible: root.exportError !== ""
                text: root.exportError
                color: "#ff7a7a"
                font: root.theme.regularFont
                wrapMode: Text.Wrap
            }

            Text {
                width: parent.width
                visible: root.exportError === ""
                    && root.exportLabels.length === 0
                text: qsTr("No exportable products found upstream")
                color: root.theme.text
                font: root.theme.regularFont
            }

            Text {
                width: parent.width
                visible: root.exportStatus !== ""
                text: root.exportStatus
                color: "#ff7a7a"
                font: root.theme.regularFont
                wrapMode: Text.Wrap
            }

            RowLayout {
                visible: root.exportIndex >= 0
                width: parent.width
                Text { text: qsTr("Format"); color: root.theme.text; font: root.theme.regularFont }
                UiComboBox {
                    theme: root.theme
                    Layout.preferredWidth: 92
                    model: root.exportFormats
                    currentIndex: Math.max(0, model.indexOf(root.exportFormat))
                    onActivated: {
                        if (!root.panelActive) root.inspectorModel.activateNode(root.nodeId)
                        root.graphModel.setExportProductFormat(root.nodeId, currentText)
                    }
                }
                Item { Layout.fillWidth: true }
            }

            Item { width: parent.width; height: 6 }

            Button {
                width: 88
                height: 28
                enabled: root.exportAvailable
                    && writePathField.text.trim().length > 0
                text: qsTr("Export")
                font: root.theme.regularFont
                background: Rectangle {
                    radius: 4
                    color: parent.down ? root.theme.sourceButtonHover : (parent.hovered ? root.theme.sourceButtonHover : root.theme.sourceButton)
                    border.width: 1
                    border.color: root.theme.sourceButtonBorder
                }
                contentItem: Text {
                    text: parent.text
                    color: root.theme.text
                    opacity: parent.enabled ? 1.0 : 0.45
                    font: parent.font
                    horizontalAlignment: Text.AlignHCenter
                    verticalAlignment: Text.AlignVCenter
                }
                onClicked: {
                    writePathField.focus = false
                    if (!root.panelActive) root.inspectorModel.activateNode(root.nodeId)
                    writeCol.commitPath(root.nodeId, writePathField.text)
                    root.graphModel.exportNode(root.nodeId)
                }
            }

            Text {
                width: parent.width
                visible: root.exportStatusText !== ""
                text: root.exportStatusText
                color: root.exportStatusSuccess ? root.theme.accent : "#ff7a7a"
                font: root.theme.regularFont
                wrapMode: Text.Wrap
            }
        }
    }

    Component {
        id: heatProbePanel
        Column {
            id: probeCol
            width: panelLoader.width; spacing: root.theme.inspectorRowSpacing
            property bool isPicking: root.graphModel.probePickingActive
                && root.probePickingOwnerNodeId === root.nodeId
            property int selectedProbeIndex: 0
            property string tempUnit: "C"

            function getProbesList() {
                const param = root.parameter(3)
                if (!param || !param.value) {
                    return [{ id: 1, name: "Probe_1", x: 0.0, y: 0.0, z: 0.0, enabled: true }]
                }
                try {
                    const parsed = typeof param.value === "string" ? JSON.parse(param.value) : param.value
                    if (Array.isArray(parsed) && parsed.length > 0) return parsed
                } catch (e) {
                }
                return [{ id: 1, name: "Probe_1", x: 0.0, y: 0.0, z: 0.0, enabled: true }]
            }

            function saveProbes(list) {
                root.setValue(3, JSON.stringify(list))
            }

            readonly property var probes: getProbesList()

            // Blender-style UIList container: List on left, [ + ], [ - ] and Marker on right
            RowLayout {
                width: parent.width
                spacing: 6

                // List Box
                Rectangle {
                    id: probeListBox
                    Layout.fillWidth: true
                    implicitHeight: Math.max(96, Math.min(180, probeRepeater.count * 28 + 8))
                    radius: 4
                    color: root.theme.inputBackground
                    border.color: probeCol.isPicking ? root.theme.accent : root.theme.subtleBorder
                    border.width: probeCol.isPicking ? 2 : 1
                    clip: true

                    Flickable {
                        id: probeListFlick
                        anchors.fill: parent
                        anchors.margins: 4
                        contentHeight: Math.max(probeListFlick.height, probeRowsCol.implicitHeight)
                        clip: true
                        boundsBehavior: Flickable.StopAtBounds

                        MouseArea {
                            anchors.fill: parent
                            z: -1
                            onClicked: probeCol.forceActiveFocus()
                        }

                        Column {
                            id: probeRowsCol
                            width: parent.width
                            spacing: 2

                            Repeater {
                                id: probeRepeater
                                model: probeCol.probes

                                Rectangle {
                                    id: rowRect
                                    required property var modelData
                                    required property int index

                                    width: probeRowsCol.width
                                    height: 26
                                    radius: 3
                                    color: (index === probeCol.selectedProbeIndex)
                                        ? Qt.rgba(root.theme.accent.r, root.theme.accent.g, root.theme.accent.b, 0.28)
                                        : (rowMouse.containsMouse ? Qt.rgba(1, 1, 1, 0.05) : "transparent")

                                    RowLayout {
                                        anchors.fill: parent
                                        anchors.leftMargin: 4
                                        anchors.rightMargin: 8
                                        spacing: 6

                                        // Inline editable probe name
                                        TextField {
                                            id: inlineNameEdit
                                            Layout.fillWidth: true
                                            Layout.preferredHeight: 22
                                            text: rowRect.modelData.name || ("Probe_" + (rowRect.index + 1))
                                            color: (rowRect.index === probeCol.selectedProbeIndex) ? "#ffffff" : root.theme.text
                                            font: root.theme.regularFont
                                            padding: 1
                                            leftPadding: 4
                                            background: Rectangle {
                                                color: inlineNameEdit.activeFocus ? root.theme.inputBackground : "transparent"
                                                border.width: inlineNameEdit.activeFocus ? 1 : 0
                                                border.color: root.theme.border
                                                radius: 2
                                            }
                                            onPressed: {
                                                probeCol.selectedProbeIndex = rowRect.index
                                            }
                                            onEditingFinished: {
                                                if (text.trim().length > 0 && text.trim() !== (rowRect.modelData.name || "")) {
                                                    let list = probeCol.getProbesList()
                                                    if (rowRect.index >= 0 && rowRect.index < list.length) {
                                                        list[rowRect.index].name = text.trim()
                                                        probeCol.saveProbes(list)
                                                    }
                                                }
                                            }
                                        }

                                        // Temperature readout: exact same font and color as probe name
                                        Text {
                                            readonly property real tempC: (root.probeTemperatures && rowRect.index < root.probeTemperatures.length)
                                                ? root.probeTemperatures[rowRect.index]
                                                : 20.0
                                            readonly property real displayVal: (probeCol.tempUnit === "F") ? (tempC * 1.8 + 32.0) : tempC
                                            text: displayVal.toFixed(2)
                                            color: (rowRect.index === probeCol.selectedProbeIndex) ? "#ffffff" : root.theme.text
                                            font: root.theme.regularFont
                                        }

                                        // Clickable unit toggle right to the right of the temperature value
                                        Text {
                                            text: probeCol.tempUnit
                                            color: (rowRect.index === probeCol.selectedProbeIndex) ? "#ffffff" : root.theme.secondaryText
                                            font: root.theme.regularFont

                                            MouseArea {
                                                anchors.fill: parent
                                                cursorShape: Qt.PointingHandCursor
                                                ToolTip.visible: containsMouse
                                                ToolTip.text: qsTr("Toggle unit (C / F)")
                                                onClicked: {
                                                    probeCol.forceActiveFocus()
                                                    probeCol.tempUnit = (probeCol.tempUnit === "C") ? "F" : "C"
                                                }
                                            }
                                        }
                                    }

                                    MouseArea {
                                        id: rowMouse
                                        anchors.fill: parent
                                        hoverEnabled: true
                                        z: -1
                                        onClicked: {
                                            probeCol.forceActiveFocus()
                                            probeCol.selectedProbeIndex = rowRect.index
                                        }
                                    }
                                }
                            }
                        }
                    }
                }

                // Vertical action column on the right: [ + ], [ - ] at top, Marker icon at bottom
                ColumnLayout {
                    Layout.preferredWidth: 28
                    Layout.preferredHeight: probeListBox.implicitHeight
                    Layout.alignment: Qt.AlignTop
                    spacing: 4

                    // Add probe (+)
                    Button {
                        Layout.preferredWidth: 28
                        Layout.preferredHeight: 28
                        text: "+"
                        font.bold: true
                        font.pixelSize: 15
                        padding: 0
                        ToolTip.visible: hovered
                        ToolTip.text: qsTr("Add probe")

                        contentItem: Text {
                            text: parent.text
                            color: root.theme.text
                            font: parent.font
                            horizontalAlignment: Text.AlignHCenter
                            verticalAlignment: Text.AlignVCenter
                        }
                        background: Rectangle {
                            radius: 4
                            color: parent.hovered ? root.theme.sourceButtonHover : root.theme.sourceButton
                            border.width: 1
                            border.color: root.theme.sourceButtonBorder
                        }
                        onClicked: {
                            let list = probeCol.getProbesList()
                            let newId = (list.length > 0) ? (list[list.length - 1].id + 1) : 1
                            list.push({
                                id: newId,
                                name: "Probe_" + newId,
                                x: 0.0,
                                y: 0.0,
                                z: 0.0,
                                enabled: true
                            })
                            probeCol.saveProbes(list)
                            probeCol.selectedProbeIndex = list.length - 1
                        }
                    }

                    // Remove probe (-)
                    Button {
                        Layout.preferredWidth: 28
                        Layout.preferredHeight: 28
                        text: "−"
                        font.bold: true
                        font.pixelSize: 15
                        padding: 0
                        enabled: probeCol.probes.length > 1
                        opacity: enabled ? 1.0 : 0.4
                        ToolTip.visible: hovered
                        ToolTip.text: qsTr("Remove selected probe")

                        contentItem: Text {
                            text: parent.text
                            color: root.theme.text
                            font: parent.font
                            horizontalAlignment: Text.AlignHCenter
                            verticalAlignment: Text.AlignVCenter
                        }
                        background: Rectangle {
                            radius: 4
                            color: parent.hovered ? root.theme.sourceButtonHover : root.theme.sourceButton
                            border.width: 1
                            border.color: root.theme.sourceButtonBorder
                        }
                        onClicked: {
                            let list = probeCol.getProbesList()
                            if (list.length > 1) {
                                list.splice(probeCol.selectedProbeIndex, 1)
                                probeCol.selectedProbeIndex = Math.max(0, Math.min(probeCol.selectedProbeIndex, list.length - 1))
                                probeCol.saveProbes(list)
                            }
                        }
                    }

                    // Flexible spacer pushing marker icon to the bottom right of the box
                    Item {
                        Layout.fillHeight: true
                    }

                    // Frameless Marker Icon at the bottom right of the probe box
                    Item {
                        Layout.preferredWidth: 28
                        Layout.preferredHeight: 28
                        Layout.alignment: Qt.AlignHCenter

                        Rectangle {
                            anchors.fill: parent
                            radius: 4
                            color: probeCol.isPicking
                                ? Qt.rgba(root.theme.accent.r, root.theme.accent.g, root.theme.accent.b, 0.2)
                                : (markerMouse.containsMouse ? root.theme.sourceButtonHover : "transparent")
                            border.width: 1
                            border.color: probeCol.isPicking ? root.theme.accent : "transparent"
                        }

                        Image {
                            anchors.centerIn: parent
                            width: 22
                            height: 22
                            source: "../textures/icons/Marker/marker_a/128w/Artboard 1.png"
                            fillMode: Image.PreserveAspectFit
                            smooth: true
                            mipmap: true
                        }

                        MouseArea {
                            id: markerMouse
                            anchors.fill: parent
                            hoverEnabled: true
                            cursorShape: Qt.PointingHandCursor
                            ToolTip.visible: containsMouse
                            ToolTip.text: probeCol.isPicking
                                ? qsTr("Cancel marker picking")
                                : qsTr("Pick surface coordinate on 3D model")
                            onClicked: {
                                probeCol.forceActiveFocus()
                                if (root.graphModel.probePickingActive) {
                                    if (root.probePickingOwnerNodeId === root.nodeId) {
                                        root.graphModel.cancelProbePicking()
                                    }
                                    return
                                }
                                if (root.nodeId > 0) {
                                    if (!root.panelActive) root.inspectorModel.activateNode(root.nodeId)
                                    root.probePickingOwnerNodeId = root.nodeId
                                    root.graphModel.startProbePicking(
                                        root.nodeId,
                                        probeCol.selectedProbeIndex)
                                }
                            }
                        }
                    }
                }
            }

            // Port parameter (aligned with probe list box)
            RowLayout {
                width: parent.width
                spacing: root.theme.inspectorLabelSpacing

                InspectorField {
                    Layout.fillWidth: true
                    theme: root.theme
                    label: qsTr("Port")
                    parameter: root.parameter(2)
                    decimals: 0
                    onValueEdited: value => root.setValue(2, value)
                }

                Item {
                    Layout.preferredWidth: 28
                    Layout.preferredHeight: 1
                }
            }

            // Display flags: Show Temperature and Show Name
            RowLayout {
                width: parent.width
                spacing: root.theme.inspectorLabelSpacing

                InspectorField {
                    Layout.fillWidth: true
                    theme: root.theme
                    editor: "bool"
                    label: qsTr("Show Temperature")
                    parameter: root.parameter(4)
                    onValueEdited: value => root.setValue(4, value)
                }

                Item {
                    Layout.preferredWidth: 28
                    Layout.preferredHeight: 1
                }
            }

            RowLayout {
                width: parent.width
                spacing: root.theme.inspectorLabelSpacing

                InspectorField {
                    Layout.fillWidth: true
                    theme: root.theme
                    editor: "bool"
                    label: qsTr("Show Name")
                    parameter: root.parameter(5)
                    onValueEdited: value => root.setValue(5, value)
                }

                Item {
                    Layout.preferredWidth: 28
                    Layout.preferredHeight: 1
                }
            }
        }
    }

    Component {
        id: genericPanel
        Column {
            width: panelLoader.width; spacing: root.theme.inspectorRowSpacing

            Column {
                width: parent.width
                spacing: root.theme.inspectorRowSpacing
                visible: root.nodeActions.length > 0
                Repeater {
                    model: root.nodeActions
                    Button {
                        required property var modelData
                        width: parent.width
                        visible: modelData.type !== 0
                        text: modelData.label
                        enabled: !ui.viewport.meshSelectionActive
                        onClicked: {
                            if (!root.panelActive) root.inspectorModel.activateNode(root.nodeId)
                            root.graphModel.triggerNodeAction(root.nodeId, modelData.id)
                        }
                    }
                }
                RowLayout {
                    width: parent.width
                    visible: root.nodeTypeId === "group" &&
                        root.groupSelectionActionId() >= 0

                    Text {
                        Layout.fillWidth: true
                        text: qsTr("Selection")
                        color: root.theme.text
                        font: root.theme.regularFont
                    }

                    ToolIconButton {
                        iconSize: 16
                        baseColor: root.theme.panelBackground
                        checked: ui.viewport.meshSelectionActive &&
                            ui.viewport.meshSelectionNodeId === root.nodeId
                        enabled: !ui.viewport.meshSelectionActive || checked
                        imageSource: "../textures/icons/Select/select_arrow/64w/Artboard 1.png"
                        ToolTip.visible: hovered
                        ToolTip.text: qsTr("Select in Viewport")
                        onClicked: {
                            if (ui.viewport.meshSelectionActive) {
                                graphModel.completeNodeAction()
                            } else {
                                if (!root.panelActive) root.inspectorModel.activateNode(root.nodeId)
                                graphModel.triggerNodeAction(
                                    root.nodeId,
                                    root.groupSelectionActionId())
                            }
                        }
                    }

                }
                RowLayout {
                    width: parent.width
                    visible: ui.viewport.meshSelectionActive &&
                        root.nodeTypeId !== "group"
                    Text {
                        Layout.fillWidth: true
                        text: qsTr("Selection (%1)").arg(ui.viewport.meshSelectionCount)
                        color: root.theme.text
                        font: root.theme.regularFont
                    }
                    Button {
                        text: qsTr("Apply")
                        onClicked: graphModel.completeNodeAction()
                    }
                    Button {
                        text: qsTr("Cancel")
                        onClicked: graphModel.cancelNodeAction()
                    }
                    Button {
                        text: qsTr("Clear")
                        onClicked: graphModel.clearNodeActionSelection()
                    }
                }
            }

            Column {
                visible: root.nodeParameters.length > 0
                width: parent.width
                spacing: root.theme.inspectorBoxSpacing
                Repeater {
                    model: root.nodeParameters
                    InspectorField {
                        required property var modelData
                        readonly property var dynamicChoices: root.nodeParameterChoices[String(modelData.id)] || []
                        width: parent.width
                        theme: root.theme
                        parameter: modelData
                        choices: dynamicChoices
                        editable: false
                        editor: modelData.dynamicChoices ? "combo" : (modelData.type === 2 ? "bool" : (modelData.type === 4 ? "combo" : (modelData.type === 3 ? "text" : "number")))
                        decimals: modelData.type === 1 ? 0 : 6
                        onValueEdited: value => root.setValue(modelData.id, value)
                    }
                }
            }

            Column {
                width: parent.width
                spacing: root.theme.inspectorRowSpacing
                visible: root.nodeInspection.length > 0
                Repeater {
                    model: root.nodeInspection
                    RowLayout {
                        required property var modelData
                        width: parent.width
                        Text {
                            text: modelData.name
                            color: root.theme.headingText
                            font: root.theme.regularFont
                        }
                        Text {
                            Layout.fillWidth: true
                            text: modelData.value
                            color: root.theme.mutedText
                            font: root.theme.regularFont
                            elide: Text.ElideRight
                        }
                    }
                }
            }

            Text {
                width: parent.width
                visible: root.nodeParameters.length === 0 &&
                    root.nodeActions.length === 0
                text: qsTr("This node has no editable actions yet")
                color: root.theme.text
                font: root.theme.regularFont
            }
        }
    }
}
